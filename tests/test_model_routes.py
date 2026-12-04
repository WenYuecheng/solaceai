from app.core.config import Settings


def test_active_default_route_matches_graph_cloud_selection():
    from app.services.ai import default_response_route
    route = default_response_route(Settings(_env_file=None, ai_provider='ollama',
                                            openai_model='cloud', ollama_model='classifier'))
    assert route.primary.provider == 'openai'
    assert route.primary.model == 'cloud'
    assert route.fallback is None


def test_explicit_client_route_does_not_mutate_global_settings():
    from app.services.ai import AgentModelProfile, AgentModelRoute, client_for_route
    settings = Settings(_env_file=None, openai_model='global')
    client = client_for_route(settings, AgentModelRoute(AgentModelProfile('openai', 'specific', 0.1, 64)))
    assert client.settings.openai_model == 'specific'
    assert client.settings.ai_max_tokens == 64
    assert settings.openai_model == 'global'


def test_legacy_dispatch_configuration_is_not_active():
    assert not any(name.startswith('agent_model_') for name in Settings.model_fields)
    assert 'agent_max_claims_per_round' not in Settings.model_fields
