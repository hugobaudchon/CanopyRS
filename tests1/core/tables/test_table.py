"""The Table base, tested with two small table types defined here."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from canopyrs1.core.tables.table import Table


class Parents(Table):
    id_column = "parent_id"


class Children(Table):
    id_column = "child_id"


def _parents(n=3):
    return Parents(pd.DataFrame({"name": [f"p{i}" for i in range(n)]}))


def test_rows_without_ids_are_numbered():
    assert list(_parents().df["parent_id"]) == [0, 1, 2]
    # Ids already in the frame are kept: they are given once.
    kept = Parents(pd.DataFrame({"parent_id": [10, 7], "name": ["a", "b"]}))
    assert list(kept.df["parent_id"]) == [10, 7]


def test_ids_found_in_another_table():
    # An id is found by its value, not as a row number.
    parents = Parents(pd.DataFrame({"parent_id": [10, 7]}))
    Children(pd.DataFrame({"parent_id": [7, 10, 7]})).check_ids(parents)


IDS_NOT_FOUND = [{"parent_id": [10, 0]}, {"parent_id": [10, None]}, {"name": ["a", "b"]}]


@pytest.mark.parametrize("columns", IDS_NOT_FOUND)
def test_ids_not_found_in_another_table(columns):
    parents = Parents(pd.DataFrame({"parent_id": [10, 7]}))
    with pytest.raises(ValueError, match="Every row of Children needs a parent_id that is in the"):
        Children(pd.DataFrame(columns)).check_ids(parents)


def test_has_column():
    children = Children(pd.DataFrame({"score": [0.5, None], "empty": [None, None]}))
    assert children.has_column("score")
    assert not children.has_column("empty")
    assert not children.has_column("missing")
    assert Children(pd.DataFrame({"score": []})).has_column("score")


def test_has_crs():
    points = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs="EPSG:32618")
    assert Children(points).has_crs
    assert not Children(points.set_crs(None, allow_override=True)).has_crs
    assert not Children(pd.DataFrame({"parent_id": [0]})).has_crs  # no geometry at all


def test_len_and_repr():
    parents = _parents(4)
    assert len(parents) == 4
    assert repr(parents) == "Parents(4 rows)"
