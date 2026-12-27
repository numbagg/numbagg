import numbagg

# The category lists `numbagg/__init__.py` exports, which the test modules
# parametrize over.
CATEGORY_LISTS = {
    "AGGREGATION_FUNCS": numbagg.AGGREGATION_FUNCS,
    "GROUPED_FUNCS": numbagg.GROUPED_FUNCS,
    "MATRIX_FUNCS": numbagg.MATRIX_FUNCS,
    "MOVE_EXP_FUNCS": numbagg.MOVE_EXP_FUNCS,
    "MOVE_EXP_MATRIX_FUNCS": numbagg.MOVE_EXP_MATRIX_FUNCS,
    "MOVE_FUNCS": numbagg.MOVE_FUNCS,
    "MOVE_MATRIX_FUNCS": numbagg.MOVE_MATRIX_FUNCS,
    "OTHER_FUNCS": numbagg.OTHER_FUNCS,
}


def test_category_lists_cover_each_public_function_once():
    """Each public function sits in exactly one category list.

    The tests reach most functions only through these lists, so a function
    missing from all of them goes untested, and one listed twice is tested
    twice.
    """
    listed = [f for funcs in CATEGORY_LISTS.values() for f in funcs]
    # `count` is an alias of `nancount`, so it is listed as `nancount`.
    assert numbagg.count is numbagg.nancount
    times_listed = {
        name: sum(getattr(numbagg, name) is f for f in listed)
        for name in numbagg.__all__
        if name not in {"__version__", "count"}
    }
    assert times_listed == dict.fromkeys(times_listed, 1)
