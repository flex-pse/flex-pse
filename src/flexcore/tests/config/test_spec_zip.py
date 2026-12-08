"""ZIP config loading: entry, size, reference and lifetime guards."""

import copy
import gc
import json
import stat
import zipfile
from pathlib import Path

import pytest

from flexcore.config import io as config_io
from flexcore.config.io import load_spec
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexConfigError
from flexcore.tests.config.test_spec_refs import _dr_program_data, costing, spec_dict

SPEC = {
    "schema_version": SCHEMA_VERSION,
    "name": "site",
    "elements": [
        {
            "kind": "time",
            "start_date": "2025-01-01",
            "end_date": "2025-01-02",
            "time_step": "1 hr",
        }
    ],
}


def _zip(tmp_path, entries):
    """Write a ZIP whose entry names are stored exactly as given, on any OS."""
    path = tmp_path / "config.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            if isinstance(name, zipfile.ZipInfo):
                # A ready-made entry, e.g. with symlink bits in external_attr.
                archive.writestr(name, data)
                continue
            info = zipfile.ZipInfo("placeholder")
            # Set after __init__, which turns backslashes into "/" on Windows.
            info.filename = name
            # A ZipInfo doesn't inherit the archive's compression; it defaults to stored.
            info.compress_type = archive.compression
            archive.writestr(info, data)
    return path


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["", "folder/"])
def test_zip_layout_and_temporary_lifetime(tmp_path, prefix):
    path = _zip(tmp_path, [(prefix + "config.json", json.dumps(SPEC))])
    spec = load_spec(path)
    root = Path(spec._temporary_directory.name)
    assert spec._base_dir == (root / "folder" if prefix else root)
    assert root.is_dir()
    assert "_temporary_directory" not in spec.model_dump()
    del spec
    gc.collect()
    assert not root.exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "../bad",
        "a/../bad",
        "/bad",
        "C:/bad",
        "a/C:bad",
        "a\\bad",
    ],
)
def test_unsafe_entries_are_rejected_before_extraction(tmp_path, monkeypatch, name):
    path = _zip(tmp_path, [("config.json", json.dumps(SPEC)), (name, "bad")])

    def must_not_extract(*args, **kwargs):
        pytest.fail("all entry guards must run before any file is extracted")

    monkeypatch.setattr(zipfile.ZipFile, "open", must_not_extract)
    with pytest.raises(FlexConfigError, match="Unsafe ZIP entry"):
        load_spec(path)


@pytest.mark.unit
def test_zip_rejects_unix_symlink(tmp_path):
    link = zipfile.ZipInfo("link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = _zip(tmp_path, [("config.json", json.dumps(SPEC)), (link, "../outside")])
    with pytest.raises(FlexConfigError, match="symlink"):
        load_spec(path)


@pytest.mark.unit
def test_zip_rejects_duplicate_names(tmp_path):
    with pytest.warns(UserWarning, match="Duplicate name"):
        path = _zip(tmp_path, [("config.json", "{}"), ("config.json", "{}")])
    with pytest.raises(FlexConfigError, match="Duplicate ZIP entry"):
        load_spec(path)


@pytest.mark.unit
def test_zip_rejects_too_many_entries(tmp_path, monkeypatch):
    path = _zip(tmp_path, [("config.json", json.dumps(SPEC)), ("extra", "")])
    monkeypatch.setattr(config_io, "_MAX_ZIP_ENTRIES", 1)
    with pytest.raises(FlexConfigError, match="too many entries"):
        load_spec(path)


@pytest.mark.unit
@pytest.mark.parametrize("hide_header_size", [False, True])
def test_zip_limits_unpacked_bytes_even_when_metadata_lies(
    tmp_path, monkeypatch, hide_header_size
):
    config = json.dumps(SPEC)
    path = _zip(tmp_path, [("config.json", config), ("large.bin", "x" * 1000)])
    monkeypatch.setattr(config_io, "_MAX_ZIP_BYTES", len(config.encode()) + 50)
    if hide_header_size:
        original = zipfile.ZipFile.infolist

        def misleading_sizes(archive):
            entries = [copy.copy(entry) for entry in original(archive)]
            for entry in entries:
                if entry.filename == "large.bin":
                    entry.file_size = 0
            return entries

        monkeypatch.setattr(zipfile.ZipFile, "infolist", misleading_sizes)
    match = "while extracting" if hide_header_size else "unpacked size"
    with pytest.raises(FlexConfigError, match=match):
        load_spec(path)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    [
        "tariff",
        "dr",
        "nested_dr",
        "price_csv",
        "history_csv",
        "unit_source",
        "nested_unit_source",
    ],
)
@pytest.mark.parametrize("absolute", [False, True])
def test_zip_rejects_references_outside_archive(tmp_path, case, absolute):
    outside = tmp_path / "outside.csv"
    outside.write_text("1\n2\n")
    escape = str(outside) if absolute else "../outside.csv"
    element = costing(0.1)
    entries = []
    if case == "tariff":
        element["tariff_source"] = escape
    elif case == "dr":
        element["dr"] = {"$source": escape}
    elif case == "price_csv":
        element = costing({"$source": escape})
    elif case in ("history_csv", "nested_dr"):
        program = _dr_program_data()
        if case == "nested_dr" and not absolute:
            escape = "../../outside.csv"
        program["historical_power"]["values_kW"] = {"$source": escape}
        if case == "nested_dr":
            entries.append(("price/dr.json", json.dumps(program)))
            element["dr"] = {"$source": "price/dr.json"}
        else:
            element["dr"] = program
    else:
        if case == "nested_unit_source":
            entries.append(("data.json", json.dumps({"values": {"$source": escape}})))
            escape = "data.json"
        element = {
            "kind": "unit",
            "name": "tank",
            "unit_model_class": "Tank",
            "costing_package": None,
            "construction_options": {"data": {"$source": escape}},
        }
    entries.insert(0, ("config.json", json.dumps(spec_dict(element))))
    with pytest.raises(FlexConfigError, match="outside the unpacked ZIP") as exc:
        load_spec(_zip(tmp_path, entries))
    assert exc.value.field in str(exc.value)
    if case == "tariff":
        assert exc.value.field == "costing.tariff_source"
    elif case in ("unit_source", "nested_unit_source"):
        assert "construction_options.data.$source" in exc.value.field
    else:
        assert exc.value.field.startswith("costing.")


@pytest.mark.unit
def test_failed_zip_load_cleans_temporary_folder(tmp_path, monkeypatch):
    original = config_io.tempfile.TemporaryDirectory
    temporary = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        temporary.append(result)
        return result

    monkeypatch.setattr(config_io.tempfile, "TemporaryDirectory", capture)
    with pytest.raises(FlexConfigError):
        load_spec(_zip(tmp_path, [("../bad", "bad")]))
    assert temporary
    assert not Path(temporary[0].name).exists()


@pytest.mark.unit
def test_normal_folder_can_still_reference_an_external_file(tmp_path):
    outside = tmp_path / "tariff.json"
    outside.write_text("tariff contents are checked at build time")
    folder = tmp_path / "config"
    folder.mkdir()
    element = costing(0.1)
    element["tariff_source"] = "../tariff.json"
    (folder / "config.json").write_text(json.dumps(spec_dict(element)))
    assert load_spec(folder).of_kind("costing")[0].tariff_source == "../tariff.json"


@pytest.mark.unit
def test_nested_dr_reference_can_use_parent_inside_archive(tmp_path):
    program = _dr_program_data()
    program["historical_power"]["values_kW"] = {"$source": "../history.csv"}
    element = costing(0.1)
    element["dr"] = {"$source": "price/dr.json"}
    path = _zip(
        tmp_path,
        [
            ("config.json", json.dumps(spec_dict(element))),
            ("price/dr.json", json.dumps(program)),
            ("history.csv", "10\n" * 24),
        ],
    )
    spec = load_spec(path)
    assert spec.of_kind("costing")[0].dr.source == "price/dr.json"
