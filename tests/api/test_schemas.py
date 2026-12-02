"""
Unit tests for API schemas — custom validation logic only.
Field definitions are self-documenting; only behavior we wrote belongs here.
"""
from datetime import datetime

import pytest
from pydantic import BaseModel, ValidationError

from agent.types import AgentConfig, ContextStatus
from api.schemas import (
    AgentMetadataResponse,
    AgentStatusResponse,
    CoreMemoryResponse,
    CreateAgentRequest,
    HealthResponse,
    MemoryBlockResponse,
    MessageItem,
    MessageRequest,
    MessagesResponse,
)
from db.models import AgentRecord

# --- Shared fixtures for serialization tests ---

_NOW = datetime(2026, 1, 1)
_CONFIG = AgentConfig(model_name="anthropic:claude-sonnet-4-20250514", tool_names=[], soft_compaction_limit=1000)
_BLOCK = MemoryBlockResponse(label="persona", description="desc", content="content", char_limit=1000, updated_at=_NOW)
_STATUS_RESPONSE = AgentStatusResponse(
    id="abc", name="status", total_tokens=1, sys_prompt_bytes=2, tool_defs_bytes=3,
    soft_compaction_limit=4, stale=False, active=True,
)


@pytest.mark.parametrize("instance", [
    pytest.param(MessageRequest(message="hello"), id="MessageRequest"),
    pytest.param(CreateAgentRequest(name="test", system_instructions="sys", config=_CONFIG), id="CreateAgentRequest"),
    pytest.param(AgentMetadataResponse(id="abc", name="test", model="anthropic:claude-sonnet-4-20250514", created_at=_NOW, updated_at=_NOW), id="AgentMetadataResponse"),
    pytest.param(_BLOCK, id="MemoryBlockResponse"),
    pytest.param(CoreMemoryResponse(blocks=[_BLOCK]), id="CoreMemoryResponse"),
    pytest.param(MessageItem(id="abc", seq_id=0, type="ModelRequest", content="{}", timestamp=_NOW), id="MessageItem"),
    pytest.param(MessagesResponse(messages=[]), id="MessagesResponse"),
    pytest.param(HealthResponse(status="ok"), id="HealthResponse"),
    pytest.param(_STATUS_RESPONSE, id="AgentStatusResponse"),
])
def test_serializes_to_json(instance: BaseModel) -> None:
    """All API schemas must serialize to valid JSON without raising."""
    instance.model_dump_json()


@pytest.mark.parametrize("empty_msg", ["", " "])
def test_message_request_rejects_empty_string(empty_msg: str) -> None:
    """MessageRequest.message must not be empty."""
    with pytest.raises(ValidationError):
        MessageRequest(message=empty_msg)


class TestAgentStatusResponseFromParts:
    """from_parts assembles identity, config, usage and runtime state — four sources.

    Two of the fields it maps are int | None byte counts, so a swap between them is a
    silent, plausible-looking wrong number. Every field here carries a distinct value for
    that reason.
    """

    def test_maps_each_source_to_its_field(self):
        record = AgentRecord(
            id="agent-1",
            name="mapped",
            agent_config=AgentConfig(
                model_name="anthropic:claude-sonnet-4-20250514", tool_names=[], soft_compaction_limit=12345
            ),
            system_instructions="",
        )
        status = ContextStatus(total_tokens=111, sys_prompt_bytes=222, tool_defs_bytes=333, stale=True)

        response = AgentStatusResponse.from_parts(record, status, active=True)

        # Each field names its source rather than repeating its value: a swap between two
        # same-typed fields then shows up as the wrong source, which is the wiring this
        # test exists to pin.
        assert response == AgentStatusResponse(
            id=record.id,
            name=record.name,
            total_tokens=status.total_tokens,
            sys_prompt_bytes=status.sys_prompt_bytes,
            tool_defs_bytes=status.tool_defs_bytes,
            soft_compaction_limit=record.agent_config.soft_compaction_limit,
            stale=status.stale,
            active=True,
        )
