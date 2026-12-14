import json

import numpy as np
import pandas as pd
import pytest

from pangeo_fish.etn_archival import (
    _read_records,
    open_etn_archival,
    read_etn_animals,
)
from pangeo_fish.io import open_tag, write_tag

PROJECT = "dummy_dst"


@pytest.fixture
def etn_root(tmp_path):
    """Small local copy of the ETN parquet export, with the ETN quirks."""
    times = pd.date_range("2023-05-03T08:00", periods=4, freq="h")
    records = []
    for tag, label in [("A1", "Pressure"), ("A2", "pressure")]:
        for i, t in enumerate(times):
            records.append([tag, t, "Temperature", 10.0 + i, "C"])
            records.append([tag, t, label, 1.5 + i, "Pa"])
    # tags with the other quirks: conflicting values, a missing sensor,
    # depth in metres, values labelled "Pa" that really are pascals
    for i, t in enumerate(times):
        records.append(["A4", t, "Temperature", 10.0, "C"])
        records.append(["A4", t, "Pressure", 1.0 + i, "Pa"])
        records.append(["A5", t, "Temperature", 10.0, "C"])
        records.append(["A6", t, "Temperature", 10.0, "C"])
        records.append(["A6", t, "Depth", 2.0, "m"])
        records.append(["A7", t, "Temperature", 10.0, "C"])
        records.append(["A7", t, "Pressure", 101325.0 + i, "Pa"])
    records.append(["A4", times[0], "Pressure", 9.0, "Pa"])
    records = pd.DataFrame(
        records,
        columns=[
            "tag_id",
            "timestamp_utc",
            "measurement_type",
            "measurement_value",
            "measurement_unit",
        ],
    )
    # exact duplicates of the first tag
    records = pd.concat([records, records[records["tag_id"] == "A1"]])
    records = records.sort_values(["tag_id", "timestamp_utc"])
    records.insert(0, "_id", [f"id{i}" for i in range(len(records))])
    records["csv_source"] = "file.csv"
    path = tmp_path / "archival" / "archival_det" / PROJECT
    path.mkdir(parents=True)
    records.to_parquet(path / "part-0.parquet", index=False, row_group_size=8)

    animal = {
        "animal_id": 1,
        "animal_project_code": PROJECT,
        "tag_serial_number": "A1",
        "tag_type": "archival",
        "acoustic_tag_id": None,
        "scientific_name": "Alosa fallax",
        "common_name": "Twaite shad",
        "capture_latitude": 51.2,
        "capture_longitude": 4.2,
        "surgery_latitude": np.nan,
        "surgery_longitude": np.nan,
        "release_date_time": pd.Timestamp("2023-05-03T09:00", tz="UTC"),
        "release_latitude": 51.1,
        "release_longitude": 4.1,
        "recapture_date_time": pd.Timestamp("2023-05-03T10:30", tz="UTC"),
    }
    second = animal | {
        "animal_id": 2,
        "tag_serial_number": "A2",
        "release_latitude": np.nan,
        "recapture_date_time": pd.NaT,
    }
    # the ETN animals table has duplicated rows; since late November 2026 (checked
    # 2026-12-02) the archival tags are in archival/animals, before in
    # acoustic/animals (see test_read_etn_animals_layouts)
    animals = pd.DataFrame([animal, animal, second])
    path = tmp_path / "archival" / "animals"
    path.mkdir(parents=True)
    animals.to_parquet(path / "part-0.parquet", index=False)
    # acoustic/animals exists but holds no archival tag
    path = tmp_path / "acoustic" / "animals"
    path.mkdir(parents=True)
    animals.iloc[:0].to_parquet(path / "part-0.parquet", index=False)

    tags = pd.DataFrame(
        {
            "tag_serial_number": ["A1", "A1"],
            "sensor_type": ["temperature", "pressure"],
            "sensor_range_min": ["2", "0"],
            "sensor_range_max": ["34", "300"],
        }
    )
    path = tmp_path / "archival" / "tags"
    path.mkdir(parents=True)
    tags.to_parquet(path / "part-0.parquet", index=False)

    return str(tmp_path)


def test_read_etn_animals(etn_root):
    animals = read_etn_animals(etn_root)
    assert len(animals) == 2


def test_read_etn_animals_layouts(etn_root, tmp_path):
    archival = pd.read_parquet(f"{etn_root}/archival/animals/part-0.parquet")
    acoustic = archival.iloc[[0]].assign(
        animal_id=5, animal_project_code="acoustic_project", tag_serial_number="B1"
    )

    # current layout: rows of both files, duplicates across the files removed
    path = tmp_path / "acoustic" / "animals"
    pd.concat([acoustic, archival.iloc[[0]]]).to_parquet(
        path / "part-0.parquet", index=False
    )
    animals = read_etn_animals(etn_root)
    assert sorted(animals["animal_id"]) == [1, 2, 5]

    # layout before late November 2026: everything in acoustic/animals
    old = tmp_path / "old"
    (old / "acoustic" / "animals").mkdir(parents=True)
    archival.to_parquet(old / "acoustic" / "animals" / "part-0.parquet", index=False)
    with pytest.warns(UserWarning, match=r"archival/animals.*FileNotFoundError"):
        animals = read_etn_animals(str(old))
    assert sorted(animals["animal_id"]) == [1, 2]

    with (
        pytest.warns(UserWarning),
        pytest.raises(FileNotFoundError, match="no ETN animals table"),
    ):
        read_etn_animals(str(tmp_path / "empty"))


def test_read_etn_animals_one_file_missing(etn_root, tmp_path):
    (tmp_path / "acoustic" / "animals" / "part-0.parquet").unlink()
    with pytest.warns(UserWarning, match=r"acoustic/animals.*FileNotFoundError"):
        animals = read_etn_animals(etn_root)
    assert sorted(animals["animal_id"]) == [1, 2]


def test_read_etn_animals_unreadable(tmp_path, monkeypatch):
    error = FileNotFoundError("HTTP 503")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr("pangeo_fish.etn_archival._read_parquet", fail)
    with (
        pytest.warns(UserWarning, match="HTTP 503"),
        pytest.raises(FileNotFoundError, match="no ETN animals table") as info,
    ):
        read_etn_animals(str(tmp_path))
    assert info.value.__cause__ is error


def test_read_etn_animals_precedence(etn_root, tmp_path):
    archival = pd.read_parquet(f"{etn_root}/archival/animals/part-0.parquet")
    path = tmp_path / "acoustic" / "animals"
    archival.iloc[[0]].assign(release_latitude=99.0).to_parquet(
        path / "part-0.parquet", index=False
    )
    animals = read_etn_animals(etn_root).set_index("animal_id")
    assert animals.loc[1, "release_latitude"] == 51.1


@pytest.mark.parametrize(
    ["tag_id", "duplicates", "units"],
    [
        ("A1", 8, ["Pressure: Pa", "Temperature: C"]),
        # other spelling of the sensor name
        ("A2", 0, ["Temperature: C", "pressure: Pa"]),
    ],
)
def test_read_records(etn_root, tag_id, duplicates, units):
    dst, stats = _read_records(PROJECT, tag_id, root=etn_root)

    assert list(dst.columns) == ["temperature", "pressure"]
    assert dst.index.name == "time"
    assert dst.index.tz is None
    assert len(dst) == 4
    assert stats["etn_records"] == 8 + duplicates
    assert stats["exact_duplicates_removed"] == duplicates
    assert stats["etn_units"] == units
    # pressure values are kept as is (dbar)
    np.testing.assert_allclose(dst["pressure"], [1.5, 2.5, 3.5, 4.5])
    assert stats["pressure_unit"].startswith("dbar (labelled 'Pa' in ETN)")


def test_read_records_depth(etn_root):
    dst, stats = _read_records(PROJECT, "A6", root=etn_root)

    np.testing.assert_allclose(dst["pressure"], 2.0)
    assert stats["pressure_unit"] == "m (depth)"


def test_read_records_pascals(etn_root):
    with pytest.warns(UserWarning, match="look like pascals"):
        _, stats = _read_records(PROJECT, "A7", root=etn_root)
    assert stats["pressure_unit"] == "Pa"


@pytest.mark.parametrize(
    ["tag_id", "match"],
    [
        ("A3", "no sensor records"),
        ("A4", "same time and sensor but different values"),
        ("A5", r"has no \['pressure'\] records"),
    ],
)
def test_read_records_errors(etn_root, tag_id, match):
    with pytest.raises(ValueError, match=match):
        _read_records(PROJECT, tag_id, root=etn_root)


def test_open_etn_archival(etn_root):
    tag = open_etn_archival(PROJECT, "A1", root=etn_root)

    assert set(tag.children) == {"dst", "tagging_events"}
    events = tag["tagging_events"].to_dataset()
    assert list(events["event_name"].values) == ["release", "fish_death"]
    release = events.sel(event_name="release")
    assert pd.Timestamp(release["time"].values) == pd.Timestamp("2023-05-03T09:00")
    assert release["latitude"].item() == 51.1
    end = events.sel(event_name="fish_death")
    assert pd.Timestamp(end["time"].values) == pd.Timestamp("2023-05-03T10:30")
    assert np.isnan(end["latitude"].item())

    assert tag.attrs["etn_animal_id"] == 1
    assert tag.attrs["sensor_ranges"] == {
        "temperature": [2.0, 34.0],
        "pressure": [0.0, 300.0],
    }
    assert "recapture" in tag.attrs["event_sources"]["end_time"]
    assert tag.attrs["pressure_unit"].startswith("dbar")


def test_open_etn_archival_missing_release(etn_root):
    with pytest.warns(UserWarning, match="incomplete release position"):
        tag = open_etn_archival(PROJECT, "A2", root=etn_root)
    events = tag["tagging_events"].to_dataset()
    # fallback to the capture position
    assert events["latitude"].sel(event_name="release").item() == 51.2
    # no recapture: last record
    end_time = pd.Timestamp(events["time"].sel(event_name="fish_death").values)
    assert end_time == pd.Timestamp("2023-05-03T11:00")

    tag = open_etn_archival(
        PROJECT,
        "A2",
        root=etn_root,
        release_position=(4.0, 51.0),
        end_time="2023-05-03T10:00",
    )
    events = tag["tagging_events"].to_dataset()
    assert events["latitude"].sel(event_name="release").item() == 51.0
    assert tag.attrs["event_sources"]["end_time"] == "user"


def test_open_etn_archival_unknown_tag(etn_root):
    with pytest.raises(ValueError, match="not found"):
        open_etn_archival("other_project", "A1", root=etn_root)


def test_open_etn_archival_several_animals(etn_root):
    animals = read_etn_animals(etn_root)
    other = animals.iloc[[0]].assign(animal_id=3)
    animals = pd.concat([animals, other], ignore_index=True)

    with pytest.raises(ValueError, match=r"several animals .*\[1, 3\]"):
        open_etn_archival(PROJECT, "A1", root=etn_root, animals=animals)

    tag = open_etn_archival(
        PROJECT, "A1", root=etn_root, animals=animals[animals["animal_id"] != 3]
    )
    assert tag.attrs["etn_animal_id"] == 1


def test_write_tag_roundtrip(etn_root, tmp_path):
    tag = open_etn_archival(PROJECT, "A1", root=etn_root)
    root = str(tmp_path / "tags")
    write_tag(tag, root, "A1")

    with open(f"{root}/A1/tagging_events.csv") as f:
        lines = f.read().splitlines()
    assert lines[0] == "event_name,time,latitude,longitude"
    assert lines[2] == "fish_death,2023-05-03T10:30:00Z,NA,NA"
    with open(f"{root}/A1/metadata.json") as f:
        assert json.load(f)["pit_tag_id"] == "A1"

    reopened = open_tag(root, "A1")
    assert reopened["dst"].to_dataset().equals(tag["dst"].to_dataset())
    np.testing.assert_array_equal(
        reopened["tagging_events/time"].values, tag["tagging_events/time"].values
    )
    assert reopened.attrs["sensor_ranges"] == tag.attrs["sensor_ranges"]


def _numeric_root(tmp_path, tag_column):
    """ETN export whose tag ids are integers, with a null measurement unit."""
    times = pd.date_range("2023-05-03T08:00", periods=3, freq="h")
    records = pd.DataFrame(
        {
            "tag_id": tag_column(len(times) * 2),
            "timestamp_utc": list(times) * 2,
            "measurement_type": ["Temperature"] * 3 + ["Pressure"] * 3,
            "measurement_value": [10.0, 11.0, 12.0, 1.0, 2.0, 3.0],
            "measurement_unit": ["C"] * 3 + [None] * 3,
        }
    )
    path = tmp_path / "archival" / "archival_det" / PROJECT
    path.mkdir(parents=True)
    records.to_parquet(path / "part-0.parquet", index=False)

    animals = pd.DataFrame(
        {
            "animal_id": [1],
            "animal_project_code": [PROJECT],
            "tag_serial_number": [1],
            "release_date_time": [pd.Timestamp("2023-05-03T09:00", tz="UTC")],
            "release_latitude": [51.1],
            "release_longitude": [4.1],
            "recapture_date_time": [pd.NaT],
        }
    )
    path = tmp_path / "acoustic" / "animals"
    path.mkdir(parents=True)
    animals.to_parquet(path / "part-0.parquet", index=False)
    # archival/animals exists but is empty (the rows are in acoustic/animals)
    path = tmp_path / "archival" / "animals"
    path.mkdir(parents=True)
    animals.iloc[:0].to_parquet(path / "part-0.parquet", index=False)

    tags = pd.DataFrame(
        {
            "tag_serial_number": [1, 1],
            "sensor_type": ["temperature", "pressure"],
            "sensor_range_min": ["2", "0"],
            "sensor_range_max": ["34", "300"],
        }
    )
    path = tmp_path / "archival" / "tags"
    path.mkdir(parents=True)
    tags.to_parquet(path / "part-0.parquet", index=False)
    return str(tmp_path)


def test_read_records_null_unit(tmp_path):
    root = _numeric_root(tmp_path, lambda n: ["1"] * n)

    with pytest.warns(UserWarning, match="unknown pressure unit 'NA'"):
        dst, stats = _read_records(PROJECT, "1", root=root)

    assert len(dst) == 3
    assert stats["etn_units"] == ["Pressure: NA", "Temperature: C"]


def test_integer_tag_ids(etn_root, tmp_path):
    # the tag is looked up as a string in the animals table and the sensor ranges
    tag = open_etn_archival(PROJECT, "A1", root=etn_root)
    assert tag.attrs["pit_tag_id"] == "A1"

    (tmp_path / "numeric").mkdir()
    root = _numeric_root(tmp_path / "numeric", lambda n: ["1"] * n)
    with pytest.warns(UserWarning, match="unknown pressure unit"):
        tag = open_etn_archival(PROJECT, 1, root=root)
    assert tag.attrs["pit_tag_id"] == "1"
    assert tag.attrs["sensor_ranges"] == {
        "temperature": [2.0, 34.0],
        "pressure": [0.0, 300.0],
    }


def test_read_sensor_ranges_integer_id(tmp_path):
    from pangeo_fish.etn_archival import _read_sensor_ranges

    root = _numeric_root(tmp_path, lambda n: ["1"] * n)

    assert _read_sensor_ranges("1", root=root)["pressure"] == [0.0, 300.0]
    assert _read_sensor_ranges(1, root=root)["pressure"] == [0.0, 300.0]


def test_non_string_tag_id_column(tmp_path):
    root = _numeric_root(tmp_path, lambda n: [1] * n)

    with pytest.raises(ValueError, match=r"column 'tag_id'.*int64"):
        _read_records(PROJECT, "1", root=root)


def test_missing_tag_id_column(tmp_path):
    root = _numeric_root(tmp_path, lambda n: ["1"] * n)
    path = tmp_path / "archival" / "archival_det" / PROJECT / "part-0.parquet"
    pd.read_parquet(path).rename(columns={"tag_id": "tag"}).to_parquet(path)

    with pytest.raises(ValueError, match="column 'tag_id' not found"):
        _read_records(PROJECT, "1", root=root)
