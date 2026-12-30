import asyncio

import pytest
from autogen_core.models import (
    CreateResult,
    UserMessage,
)
from autogen_ext.experimental.task_centric_memory.utils import PageLogger
from autogen_ext.experimental.task_centric_memory.utils.chat_completion_client_recorder import (
    ChatCompletionClientRecorder,
)
from autogen_ext.models.replay import ReplayChatCompletionClient

session_file_path = str("./session_1.json")


@pytest.mark.asyncio
async def test_record() -> None:
    """Test that in record mode, create() records the interaction and writes to disk on finalize()."""
    logger = PageLogger(config={"level": "DEBUG", "path": "./logs"})
    logger.enter_function()

    mock_client = ReplayChatCompletionClient(
        [
            "Response to message 1",
        ]
    )
    recorder = ChatCompletionClientRecorder(
        mock_client, mode="record", session_file_path=session_file_path, logger=logger
    )

    messages = [UserMessage(content="Message 1", source="User")]
    response = await recorder.create(messages)
    assert isinstance(response, CreateResult)
    assert response.content == "Response to message 1"

    recorder.finalize()
    logger.leave_function()


@pytest.mark.asyncio
async def test_replay() -> None:
    """
    Test that in replay mode, create() replays the recorded response if the messages match,
    and raises an error if they do not or if records run out.
    """
    logger = PageLogger(config={"level": "DEBUG", "path": "./logs"})
    logger.enter_function()

    mock_client = ReplayChatCompletionClient(
        [
            "Response that should not be returned",
        ]
    )
    recorder = ChatCompletionClientRecorder(
        mock_client, mode="replay", session_file_path=session_file_path, logger=logger
    )

    messages = [UserMessage(content="Message 1", source="User")]
    response = await recorder.create(messages)
    assert isinstance(response, CreateResult)
    assert response.content == "Response to message 1"

    recorder.finalize()
    logger.leave_function()


if __name__ == "__main__":
    asyncio.run(test_record())
    asyncio.run(test_replay())


def test_record_finalize_allows_bare_filename(tmp_path, monkeypatch) -> None:
    """A session filename without a parent directory is valid in the working directory."""
    class SilentLogger:
        def enter_function(self):
            pass

        def leave_function(self):
            pass

        def info(self, _message):
            pass

        def error(self, _message):
            pass

    monkeypatch.chdir(tmp_path)
    recorder = object.__new__(ChatCompletionClientRecorder)
    recorder.mode = "record"
    recorder.session_file_path = "session.json"
    recorder.records = []
    recorder.logger = SilentLogger()

    recorder.finalize()

    assert (tmp_path / "session.json").read_text() == "[]"

