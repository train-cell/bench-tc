# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities. Report them privately via the repository's **Security → Report a vulnerability** (GitHub Security Advisories) feature.

We aim to acknowledge reports within 72 hours and ship a fix or mitigation promptly for confirmed issues.

## Security Model & Scope

- **Sandbox isolation:** `bench-tc` executes model-generated code and stateful agentic environments (`P09`–`P14`) inside local sandboxes with outbound network blocking, timeout kills, and resource limits. Escaping the sandbox or bypassing network/filesystem restrictions is in scope for security reports.
- **API keys & credentials:** Frontier API keys are read exclusively from environment variables referenced by `api_key_env` in `config/models.yaml` and must never be committed or logged in telemetry/reports.
- **Defensive-only security tasks (`P13`):** All security and safety tasks are strictly synthetic and local. Do not submit real-world exploits, live targets, or credential-harvesting payloads.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 3.0.x   | Yes       |
| < 3.0   | No        |
