# Security Policy

## Supported versions

Security fixes are made on the latest released version only.

| Version | Supported |
|---|---|
| 0.4.x (latest) | yes |
| older | no |

## Reporting a vulnerability

Please do not open a public issue. Report it privately through
[GitHub security advisories](https://github.com/francescopaolopassaro/DesireeIA/security/advisories/new).

Include the version, the platform, the steps to reproduce and the impact you expect. A model file or an input that
triggers the problem helps a lot.

You can expect a first answer within 14 days. Please give us a reasonable time to release a fix before you publish
the details.

## Scope

Of particular interest: memory safety of the native engine when it reads untrusted files (GGUF, safetensors, images,
saved sessions), and authentication or path handling in the server.
