import pytest

from pangeo_fish.functoolz import Pipeline, lookup


def test_lookup_returns_value():
    assert lookup({"a": 1, "b": 2}, "a") == 1


@pytest.mark.parametrize("value", [None, 0, "", False, []])
def test_lookup_returns_falsy_values(value):
    assert lookup({"a": value}, "a") is value


def test_lookup_unknown_key():
    with pytest.raises(ValueError, match="unknown key: missing"):
        lookup({"a": 1}, "missing")


def test_lookup_custom_message():
    with pytest.raises(ValueError, match="no such variable: missing"):
        lookup({"a": 1}, "missing", message="no such variable: {key}")


def test_pipeline_pipe_returns_new_pipeline():
    pipeline = Pipeline([1, 2, 3])

    result = pipeline.pipe(sum)

    assert isinstance(result, Pipeline)
    assert result.data == 6
    assert pipeline.data == [1, 2, 3]


def test_pipeline_chaining():
    result = Pipeline([1, 2, 3]).pipe(sum).pipe(str).pipe(len)

    assert result.data == 1


def test_pipeline_pipe_passes_extra_arguments():
    result = Pipeline(2).pipe(pow, 3)

    assert result.data == 8


def test_pipeline_pipe_passes_keyword_arguments():
    def scale(value, *, factor):
        return value * factor

    result = Pipeline(3).pipe(scale, factor=4)

    assert result.data == 12


def test_pipeline_keeps_subclass_type():
    class SubPipeline(Pipeline):
        pass

    result = SubPipeline(1).pipe(lambda value: value + 1)

    assert type(result) is SubPipeline
    assert result.data == 2
