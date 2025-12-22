# Security Policy

## Never commit secrets
Do not commit secrets to this repository, including (but not limited to):

- API keys, access tokens, or private keys
- Credentials files (JSON, TOML, YAML, etc.)
- Account- or environment-specific identifiers
- Any files containing production connection strings

If you accidentally commit a secret, rotate it immediately and rewrite history as needed.

## Supported data
This project is intended to work with public datasets and publicly shareable derived outputs. Avoid adding proprietary, restricted, or personally identifiable data to the repository.

## Credentials for deployments
Any credentials required to run Citylens in a hosted environment must be supplied privately by the deployer and must not be committed to this repo. Public documentation intentionally omits deployment-specific credential configuration.

## Reporting a vulnerability
If you discover a security issue, please open a private report to the maintainers rather than filing a public issue with exploit details.
