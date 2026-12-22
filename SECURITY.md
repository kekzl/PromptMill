# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 3.5.x   | :white_check_mark: |
| < 3.5   | :x:                |

## Security Considerations

### Network Binding

PromptMill is reachable from the local machine only by default: the app binds
`127.0.0.1`, and docker compose publishes the container port on `127.0.0.1`.
The images bind `0.0.0.0` inside the container, so with a plain `docker run` the
`-p` mapping decides. Docker port mappings bypass ufw and firewalld.

To open it to a network, set `PROMPTMILL_BIND=0.0.0.0` and `PROMPTMILL_PASSWORD`.

### Access Control

| Check | Default | Setting |
|:------|:--------|:--------|
| Password for UI, API and docs (Basic or Bearer) | off | `PROMPTMILL_PASSWORD` |
| Host allowlist against DNS rebinding | off | `ALLOWED_HOSTS` |
| State-changing requests from other websites are refused | on | - |
| Request bodies over 1 MiB or without a declared size are refused | on | - |
| At most 8 generations running or waiting, then 503 | on | - |

`/health` is always public. It reports version, model path and disk usage.

Without a password, anyone who can reach the port can generate prompts, trigger
model downloads and delete downloaded models. The password is sent with every
request, so use HTTPS on untrusted networks. There is no lockout after failed
attempts: use a long random password, and rate limiting in the reverse proxy.

A reverse proxy must pass the original host name as `Host` or
`X-Forwarded-Host`, otherwise browser requests can be refused as cross-site.

### Container Security

The Docker images:
- Run as non-root user (`promptmill`, UID 1000) that can only write to the model volume
- Install exact, hash-checked versions from `uv.lock`
- Carry an SBOM and a signed build provenance

docker compose also drops all capabilities, forbids privilege escalation and
limits the process count. The CPU service runs on a read-only root filesystem.

### Model Downloads

Models are downloaded from Hugging Face Hub over HTTPS, pinned to a commit. The
SHA-256 digest is checked after the download, and a file that differs is deleted.
Files that were already in the volume are not checked again.

### Privacy

Gradio analytics and Hugging Face telemetry are turned off, and no web fonts are
loaded. `/docs` is the exception: Swagger UI loads its assets from a CDN.

### Input Validation

Both the UI and the REST API validate through the same domain value object:
- Prompt length limit (10,000 characters)
- Temperature range (0.1-2.0)
- Token limit (100-2000)
- Unknown targets and models are rejected with 404 before any model is loaded

## Reporting a Vulnerability

If you discover a security vulnerability, please:

1. **Do NOT** open a public issue
2. Email the maintainer directly or use GitHub's private vulnerability reporting
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

We aim to respond within 48 hours and will work with you to address the issue.

## Security Best Practices

When opening PromptMill to a network:

1. **Set `PROMPTMILL_PASSWORD`** to a long random value
2. **Use an HTTPS reverse proxy** and set `ALLOWED_HOSTS` to its host name
3. **Keep Docker images updated** for security patches
4. **Limit network access** to trusted users
