# Building the installed app

A clinician downloads `Dexterity-Assessment-Mac.dmg` (Apple silicon) or
`Dexterity-Assessment-Windows-Setup.exe`. Both contain the same program, built with
PyInstaller from this repository. `ue_assess.launcher` serves the web app on the
loopback address, opens the browser, and shows a Dock icon (Mac) or a tray icon
(Windows) with Open and Quit. Settings, results and model files live in the user's
application-data folder, never in the program folder (`ue_assess.config`). For how
it looks to a user, see [docs/install.md](../docs/install.md).

    entry.py                     what the built program runs
    dexterity_assessment.spec    the PyInstaller build
    build.py                     PyInstaller, then the disk image (Mac) or the installer (Windows)
    windows_installer.iss        the Inno Setup installer
    smoke_test.py                starts a built app as a fresh installation and checks it
    notices.py                   writes THIRD-PARTY-NOTICES.txt for the build (called by the .spec)
    requirements-app.txt         the build tools, at the versions used
    requirements-lock.txt        every package a build installs, at the tested versions
    entitlements.plist           for a signed Mac build (hardened runtime)
    make_icons.py, icon.*        the app icon, drawn from webapp/icon.svg

## Releases

[.github/workflows/release.yml](../.github/workflows/release.yml) builds both on
GitHub. Set the version in `pyproject.toml`, then tag it:

    git tag v0.1.0
    git push origin v0.1.0

The workflow:

1. runs the tests;
2. builds on macOS 15 (Apple silicon) and Windows;
3. installs each build the way a user would: from the disk image on the Mac, and
   with the installer, silently, on Windows (where it also uninstalls it afterward);
4. runs `smoke_test.py --download` on the installed app, which also fetches the
   model files from their publishers through the app;
5. attaches both files to a **draft** release, together with LICENSE and the
   third-party notices of each build.

Check the draft, then publish it. "Run workflow" on the Actions page builds and
checks without making a release. The files from each run are kept under the run's
artifacts for 7 days (`retention-days` in the workflow); the release keeps its own
copies.

The Windows build has not run yet. The first run of the workflow will be its first test.

## Building on your own computer

On the system you build for (macOS on Apple silicon, or Windows with
[Inno Setup 6](https://jrsoftware.org/isinfo.php)), with Python 3.12:

    python3.12 -m venv build-env
    build-env/bin/pip install --no-deps -r packaging/requirements-lock.txt     (Windows: build-env\Scripts\pip)
    build-env/bin/pip install --no-deps --no-build-isolation -e .
    build-env/bin/pip check
    build-env/bin/python packaging/build.py
    build-env/bin/python packaging/smoke_test.py "packaging/dist/Dexterity Assessment.app" --models /path/to/models

`requirements-lock.txt` pins every package, including the ones pulled in by other
packages, so that a build gets the libraries that were tested. `--no-deps` keeps pip
from adding any, and `pip check` fails if the lock lacks one this system needs.
`build.py` stops when the environment differs from the lock (`--unlocked` builds anyway,
not for a release). When a version changes in `requirements.txt` or
`requirements-app.txt`, change it in the lock as well; `tests/test_packaging.py` checks
that they agree.

`--out FOLDER` puts `build/` and `dist/` elsewhere. On a Mac, build on an APFS disk:
exFAT has no symbolic links, which an app bundle needs.

The Mac build records in the app the oldest macOS it opens on. That is the newest
version any of its libraries was built for (the tested OpenCV wheel needs macOS 15).
Homebrew's Python is built for the macOS it runs on, so an app built with it opens only
on that version and later (macOS 26 for the build tried here). The workflow stops when
its build needs a macOS newer than 15, the version named in README.md and
docs/install.md.

## Signing (not done yet)

Unsigned, the Mac app is stopped by Gatekeeper and the Windows installer by
SmartScreen, and users must allow them by hand (docs/install.md explains how). To sign:

**Mac.** Needs an Apple Developer Program membership and a "Developer ID
Application" certificate in the keychain of the building Mac. Choose a bundle
identifier under a domain you control and keep it for every version.

    export UE_ASSESS_BUNDLE_ID=org.example.dexterity-assessment
    export UE_ASSESS_CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
    python packaging/build.py      # signs every library and the app with the hardened runtime, then the disk image
    xcrun notarytool store-credentials ue-assess --apple-id you@example.org --team-id TEAMID   # once
    xcrun notarytool submit packaging/dist/Dexterity-Assessment-Mac.dmg --keychain-profile ue-assess --wait
    xcrun stapler staple packaging/dist/Dexterity-Assessment-Mac.dmg
    spctl --assess --type open --context context:primary-signature -v packaging/dist/Dexterity-Assessment-Mac.dmg

The hardened runtime may need more entitlements than `entitlements.plist` lists; run
the smoke test and one analysis on the signed app before publishing it. On GitHub,
import the certificate into a temporary keychain in the workflow (stored as an
encrypted secret) before `build.py`.

**Windows.** Needs a code-signing certificate (or Azure Trusted Signing). Sign the
program before Inno Setup packs it, and the installer after:

    signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a "packaging\dist\Dexterity Assessment\Dexterity Assessment.exe"
    signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a "packaging\dist\Dexterity-Assessment-Windows-Setup.exe"

(`build.py --skip-pyinstaller` makes the installer again from a signed program folder.)

## What the smoke test checks

First it checks that the app contains `LICENSE` and `THIRD-PARTY-NOTICES.txt`. Then
it starts the app with `--headless --no-browser` and an application-data folder of
its own, and checks that:

- the page and the API answer on 127.0.0.1 and not on the computer's network address;
- a request from another site's page is refused;
- settings, results and models default to the application-data folder;
- a fresh installation lacks the model files and gets them (downloaded with
  `--download`, copied with `--models`);
- a second start finds the first and exits;
- the page's Quit stops the app, which records the quit and frees its port.

## Licenses in the app

The build puts the project's `LICENSE` and `THIRD-PARTY-NOTICES.txt` among the app's
own files (`Contents/Resources` in the Mac app, `_internal` in the Windows program
folder), and `build.py` copies both into `dist/` for the release
(`THIRD-PARTY-NOTICES-Mac.txt`, `THIRD-PARTY-NOTICES-Windows.txt`). `notices.py`
makes the notices from what PyInstaller collected: every Python package in the
app, with the license its metadata declares and the license files it ships;
PyInstaller, whose loader is the app's executable; the ffmpeg program from
imageio-ffmpeg, with what it reports about its build and license; and the Python
the app was built with. It does not interpret any of them. `build.py` then lists what the
notices could not establish, such as a library that belongs to no package or a
package that declares no license. Read that list before publishing a release.

The bundled ffmpeg is built with `--enable-gpl` and states the GNU General Public
License as its license (section 2 of the notices). What that requires of whoever
distributes the app, such as offering its source code, has not been settled.
