from __future__ import annotations

import asyncio
import random
import unittest
from dataclasses import replace
from pathlib import Path

from park_anomaly.config import FallbackConfig, ProviderConfig, VlmPoolConfig, load_config
from park_anomaly.domain import ModelRequest
from park_anomaly.model_pool import (
    CircuitState,
    MockAdapter,
    ModelPoolUnavailable,
    ProviderFailure,
    VlmPool,
    _parse_response_envelope,
)


class CountingAdapter(MockAdapter):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config, [{"observations": []}], delay_seconds=0.02)
        self.current = 0
        self.maximum = 0

    async def complete(self, value: ModelRequest) -> tuple[dict[str, object], str | None]:
        self.current += 1
        self.maximum = max(self.maximum, self.current)
        try:
            result, upstream = await super().complete(value)
            return dict(result), upstream
        finally:
            self.current -= 1


def request(identifier: str = "req_test") -> ModelRequest:
    return ModelRequest(
        identifier,
        "frame_observation",
        "observe",
        ("data:image/jpeg;base64,AA==",),
    )


class ModelPoolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.config = load_config(Path("configs/default.yaml"))

    async def test_temporary_failure_falls_back_within_two_attempts(self) -> None:
        first, second = self.config.vlm_pool.providers
        adapters = {
            first.name: MockAdapter(
                first, [ProviderFailure("temporary", retriable=True)]
            ),
            second.name: MockAdapter(second, [{"observations": []}]),
        }
        pool = VlmPool(self.config.vlm_pool, adapters, randomizer=random.Random(1))
        pool._providers[1].in_flight = 1
        try:
            response = await pool.complete(request())
            self.assertEqual(response.provider, second.name)
            self.assertEqual(response.attempts, 2)
        finally:
            await pool.close()

    async def test_permanent_failure_disables_provider_without_key_leak(self) -> None:
        first = self.config.vlm_pool.providers[0]
        pool_config = VlmPoolConfig(
            "least_busy_weighted_fallback",
            FallbackConfig(True, 1, 300),
            (first,),
        )
        adapter = MockAdapter(first, [ProviderFailure("authentication failed", retriable=False)])
        pool = VlmPool(pool_config, {first.name: adapter})
        try:
            with self.assertRaises(ProviderFailure) as context:
                await pool.complete(request())
            self.assertNotIn(first.api_key.reveal(), str(context.exception))
            self.assertEqual(pool._providers[0].state, CircuitState.DISABLED)
        finally:
            await pool.close()

    async def test_circuit_half_open_after_300_seconds(self) -> None:
        first = self.config.vlm_pool.providers[0]
        clock = [10.0]
        pool_config = VlmPoolConfig(
            "least_busy_weighted_fallback",
            FallbackConfig(True, 1, 300),
            (first,),
            failure_threshold=1,
        )
        adapter = MockAdapter(
            first,
            [ProviderFailure("timeout", retriable=True), {"observations": []}],
        )
        pool = VlmPool(pool_config, {first.name: adapter}, clock=lambda: clock[0])
        try:
            with self.assertRaises(ModelPoolUnavailable):
                await pool.complete(request("req_1"))
            self.assertEqual(pool._providers[0].state, CircuitState.OPEN)
            clock[0] = 311.0
            response = await pool.complete(request("req_2"))
            self.assertEqual(response.provider, first.name)
            self.assertEqual(pool._providers[0].state, CircuitState.CLOSED)
        finally:
            await pool.close()

    async def test_timeout_and_concurrency_values_come_from_profile(self) -> None:
        for provider in self.config.vlm_pool.providers:
            self.assertEqual(provider.timeout, 240)
            self.assertEqual(provider.max_concurrency, 4)
        self.assertEqual(self.config.vlm_pool.fallback.max_attempts, 2)
        self.assertEqual(self.config.vlm_pool.fallback.cooldown_seconds, 300)

    async def test_provider_semaphore_caps_active_requests_at_four(self) -> None:
        first = self.config.vlm_pool.providers[0]
        pool_config = VlmPoolConfig(
            "least_busy_weighted_fallback",
            FallbackConfig(True, 1, 300),
            (first,),
        )
        adapter = CountingAdapter(first)
        pool = VlmPool(pool_config, {first.name: adapter})
        try:
            await asyncio.gather(*(pool.complete(request(f"req_{index}")) for index in range(12)))
            self.assertEqual(adapter.maximum, 4)
        finally:
            await pool.close()

    async def test_invalid_schema_falls_back_to_second_provider(self) -> None:
        first, second = self.config.vlm_pool.providers
        adapters = {
            first.name: MockAdapter(
                first,
                [
                    ProviderFailure(
                        "provider returned an invalid observation JSON schema",
                        retriable=True,
                    )
                ],
            ),
            second.name: MockAdapter(second, [{"observations": []}]),
        }
        pool = VlmPool(self.config.vlm_pool, adapters, randomizer=random.Random(1))
        pool._providers[1].in_flight = 1
        try:
            response = await pool.complete(request("req_schema_fallback"))
            self.assertEqual(response.provider, second.name)
            self.assertEqual(response.attempts, 2)
        finally:
            await pool.close()


class ResponseParserTests(unittest.TestCase):
    def test_extracts_json_after_thinking_and_markdown(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>internal text</think>\n结果如下：\n"
                            "```json\n{\"observations\": []}\n```"
                        )
                    }
                }
            ]
        }
        self.assertEqual(_parse_response_envelope(response), {"observations": []})

    def test_extracts_gateway_wrapped_and_double_encoded_json(self) -> None:
        response = {
            "data": {
                "choices": [
                    {
                        "message": {
                            "content": '"{\\\"observations\\\": []}"'
                        }
                    }
                ]
            }
        }
        self.assertEqual(_parse_response_envelope(response), {"observations": []})

    def test_rejects_mapping_without_observations(self) -> None:
        with self.assertRaises(ValueError):
            _parse_response_envelope(
                {"choices": [{"message": {"content": '{"message": "none"}'}}]}
            )

    def test_normalizes_qwen_bbox_2d_detection_list(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "content": (
                            '[{"bbox_2d":[100,200,300,800],"label":"person",'
                            '"score":0.9,"description":"画面左侧人员"}]'
                        )
                    }
                }
            ]
        }
        parsed = _parse_response_envelope(response)
        observation = parsed["observations"][0]
        self.assertEqual(observation["bbox"], [100.0, 200.0, 300.0, 800.0])
        self.assertEqual(observation["foot_point"], [200.0, 800.0])
        self.assertEqual(observation["target_id"], "person_1")


if __name__ == "__main__":
    unittest.main()
