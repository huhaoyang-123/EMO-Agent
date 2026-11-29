from emo_agent.agent import client


def test_local_dotenv_fallback_and_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    assert client.deepseek_settings(tmp_path) == ("", "")
    (tmp_path / ".env").write_text(
        'DEEPSEEK_API_KEY="local-test-credential"\nDEEPSEEK_MODEL=demo-model\n',
        encoding="utf-8-sig",
    )
    assert client.deepseek_settings(tmp_path) == ("local-test-credential", "demo-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-test-credential")
    monkeypatch.setenv("DEEPSEEK_MODEL", " ")
    assert client.deepseek_settings(tmp_path) == ("environment-test-credential", "demo-model")


def test_dotenv_remains_local_and_key_reaches_client(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("UNRELATED_SECRET", "unrelated")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=${UNRELATED_SECRET}\n", encoding="utf-8")
    assert client.deepseek_settings(tmp_path)[0] == "${UNRELATED_SECRET}"
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(client, "OpenAI", fake_client)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=local-test-credential\n", encoding="utf-8")
    key, _ = client.deepseek_settings(tmp_path)
    client.create_client({"api_timeout_seconds": 10}, api_key=key)
    assert captured["api_key"] == "local-test-credential"
    assert captured["base_url"] == "https://api.deepseek.com"
