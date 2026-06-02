import asyncio

from wyoming_moonshine.__main__ import build_info, create_parser


def test_parse_args_defaults() -> None:
    parser = create_parser()
    args = parser.parse_args([])

    assert args.uri == "tcp://0.0.0.0:10300"
    assert args.model == "moonshine/base"
    assert args.language == "en"
    assert args.backend == "moonshine-onnx"
    assert args.model_precision == "float"
    assert args.models_dir is None
    assert args.offline is False
    assert args.warmup is False


def test_parse_args_runtime_options() -> None:
    parser = create_parser()
    args = parser.parse_args(
        [
            "--models-dir",
            "C:\\models",
            "--data-dir",
            "C:\\cache",
            "--model-precision",
            "float",
            "--offline",
            "--warmup",
        ]
    )

    assert args.models_dir == "C:\\models"
    assert args.data_dir == "C:\\cache"
    assert args.model_precision == "float"
    assert args.offline is True
    assert args.warmup is True


def test_build_info_event_structure() -> None:
    info_event = build_info(
        model_name="moonshine/base",
        language="ja",
        backend_name="moonshine-onnx",
    ).event()

    assert info_event.type == "info"
    assert "asr" in info_event.data
    assert len(info_event.data["asr"]) == 1

    asr_program = info_event.data["asr"][0]
    assert asr_program["name"] == "moonshine-onnx"
    assert asr_program["installed"] is True
    assert asr_program["models"][0]["name"] == "moonshine/base"
    assert asr_program["models"][0]["languages"] == ["ja"]


def test_run_uses_asyncio(monkeypatch) -> None:
    called = {}

    async def fake_async_main() -> None:
        called["done"] = True

    monkeypatch.setattr("wyoming_moonshine.__main__.async_main", fake_async_main)
    from wyoming_moonshine.__main__ import run

    run()

    assert called == {"done": True}
