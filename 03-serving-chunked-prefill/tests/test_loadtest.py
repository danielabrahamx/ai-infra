import asyncio

import pytest

from loadtest import read_stream, summarize


async def stream(*events):
    for event in events:
        yield b"data: " + event + b"\n"


def test_measure_text_gaps_separately_from_token_usage():
    events = stream(b'{"choices":[{"text":"two words"}]}',
                    b'{"choices":[],"usage":{"completion_tokens":2}}', b'[DONE]')
    stamps, tokens = asyncio.run(read_stream(events))
    assert len(stamps) == 1 and tokens == 2
    result = summarize([(0.1, [], tokens)], wall=1)
    assert result["tok_per_s"] == 2 and result["chunks_per_s"] == 1
    assert result["itl_max_s"] is None and result["itl_p999_s"] is None


def test_nearest_rank_and_missing_usage():
    result = summarize([(0.1, list(range(1, 101)), None)], wall=2)
    assert result["itl_p99_s"] == 99
    assert result["itl_max_s"] == 100
    assert result["tok_per_s"] is None


@pytest.mark.parametrize("ending", [(), (b'{"error":"failed"}', b'[DONE]')])
def test_partial_response_invalidates_run(ending):
    with pytest.raises(ValueError):
        asyncio.run(read_stream(stream(b'{"choices":[{"text":"partial"}]}', *ending)))
