# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `v1.0.x` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities (such as GGUF parser memory safety bugs, HTTP server issues, or buffer overflows) through public GitHub issues.

Instead, use **GitHub Private Vulnerability Reporting**:

1. Go to the **Security** tab of [rishaprajchaudhary/Moebix](https://github.com/rishaprajchaudhary/Moebix/security/advisories).
2. Click **Report a vulnerability**.
3. Include a minimal reproduction (command line flags, GGUF metadata/structure if relevant, OS/compiler, and crash trace or PoC).

You can expect an initial acknowledgment within **7 days**.

## Deployment Notes

- **Local binding by default:** `ext_loop_moe_engine serve` binds to `127.0.0.1` by default and does not enforce authentication. Do not expose `--host 0.0.0.0` directly to untrusted networks without placing it behind an authenticated reverse proxy.
- **Model files:** Only load `.gguf` files from trusted sources.
