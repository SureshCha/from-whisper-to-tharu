---
title: Tharu Community Contributions
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# Tharu community contributions

This package contains the real contribution workflow: browser recording and uploads, text and
translation submission, source links (stored only as leads), withdrawal by private receipt code, a
published-materials page, and a separate curator workspace at `/admin`.

The public collection switch is **off by default**. When closed, the form is disabled and the site
does not accept contributions. Do not open it until the consent wording is approved and a durable,
private storage volume is configured. The curator route requires its own username and password.
Recordings are not published or used for training unless the contributor separately agrees; when
immediate publication is enabled, that checkbox clearly warns the contributor that material is
public as soon as it is submitted.

## Required secrets and settings

Set these in the hosting provider's secret/environment settings, never in Git:

- `THARU_CURATOR_USERNAME`
- `THARU_CURATOR_PASSWORD` — at least 16 characters
- `THARU_DATA_DIR` — absolute path on a durable storage volume

The following must remain unset/false until the related review is complete:

- `THARU_COLLECTION_OPEN` — set to `true` only after consent and storage are ready
- `THARU_PERSISTENT_STORAGE` — set to `true` only when the configured path is on a verified
  persistent volume
- `THARU_CONSENT_VERSION` — approved version identifier for the displayed consent wording
- `THARU_CONSENT_TEXT` — approved text shown to contributors
- `THARU_PUBLISH_IMMEDIATELY` — set to `true` only after the public-release consent explicitly
  describes immediate public access

The application refuses to open collection when the consent version or persistent-storage
confirmation is missing. Immediate-public mode additionally requires approved public-release
wording and a separate per-submission opt-in.

## Build and test locally

From the project root:

```powershell
py -3 -m unittest tests.test_community_intake -v
```

For a Space repository, place `app.py`, `Dockerfile`, and `requirements.txt` from this folder at the
Space root, and also copy this project's `data_acquisition/community_intake` package to
`data_acquisition/community_intake` in the Space repository. The deployment app imports that package.

Do not use a free ephemeral container filesystem for real recordings: restarts or rebuilds can
discard submissions. This repository does not yet include a hosted object-storage adapter, automated
30-day retention job, abuse/rate limiting, or a reviewed consent document. Those are deployment
blockers, not features to bypass with environment variables.
