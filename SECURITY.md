# Security Policy

## Reporting a Vulnerability

Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.

Instead, please use GitHub's **Private vulnerability reporting** feature for this repository:

1. Go to the **Security** tab of this repository.
2. Select **Report a vulnerability**.
3. Describe the vulnerability, including:
   - A description of the issue and its potential impact
   - Steps to reproduce, if applicable
   - The affected version, commit, or component
   - Any suggested fix or mitigation, if known

You can also start a report directly from the repository's Security tab at `https://github.com/Altena-Works/Lux/security/advisories/new`.

## What to Expect

- We will acknowledge receipt of your report as soon as we reasonably can.
- We will investigate the report and keep you informed of our progress.
- If the report is confirmed, we will work on a fix and coordinate disclosure with you before making the details public.
- We ask that you do not disclose the vulnerability publicly until a fix has been released and we have agreed on a disclosure timeline.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| Latest `main` | Yes |
| Older releases | Best effort |

Security fixes are generally applied to the latest `main` branch. If you are using an older release, please check whether the issue also affects `main`.

## Scope

This policy covers the code in this repository, including the `src/photon_r` package and the scripts in `scripts/`. Dependencies are covered by their own upstream security policies; vulnerabilities in dependencies should be reported upstream, although we welcome reports about how a dependency vulnerability affects this project.
