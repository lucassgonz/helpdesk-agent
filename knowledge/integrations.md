# Integrations

## HubSpot
The HubSpot integration syncs contacts and deals every 15 minutes. It requires a HubSpot user with Super Admin permission. Custom properties must be mapped under Settings > Integrations > HubSpot > Field mapping.

## Webhooks
Outgoing webhooks are signed with HMAC SHA-256 in the X-Signature header. Failed deliveries are retried 5 times with exponential backoff. Webhooks are available on Growth and Enterprise plans.

## API
The REST API is available on Growth and Enterprise plans. Rate limit is 100 requests per minute per API key. API keys are created under Settings > Developers.
