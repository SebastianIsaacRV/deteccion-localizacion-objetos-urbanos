# Security Policy

This is an academic computer-vision project. It does not handle user data or run
as a service, so its security surface is small.

## Reporting a vulnerability

If you find a security issue (for example, a leaked credential in the history or
a vulnerable dependency), please open a private report via GitHub's
["Report a vulnerability"](https://github.com/SebastianIsaacRV/deteccion-localizacion-objetos-urbanos/security/advisories/new)
feature, or open an issue that describes the problem without disclosing sensitive
details.

## Secrets

- No real credentials are stored in this repository. The Roboflow API key used by
  the notebook is read from the environment (`ROBOFLOW_API_KEY`); see
  `.env.example`. Never commit your real `.env`.
- If you fork this project and add credentials, keep them in `.env` (git-ignored)
  and rotate any key that is ever committed by accident.

## Dependencies

Dependencies are declared with version ranges in `pyproject.toml` /
`requirements.txt`. Keep them up to date and review security advisories for the
ML stack (PyTorch, Ultralytics, OpenCV, Albumentations).
