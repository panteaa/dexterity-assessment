# Install and start the app

The app runs on one computer and opens in its web browser. Nothing is sent to
another computer; the only time it uses the internet is to fetch the hand model
files once, and even that can be done from a USB stick instead.

## What you need

- **Mac**: Apple silicon (M1 or later), macOS 15 or later.
- **Windows**: Windows 10 or 11, 64-bit.
- About 0.5 GB for the app, plus room for the results (about 30 MB per minute of
  recording) on the computer or on a protected drive.

> **The Windows version has not been tried yet.** It has not yet been built or
> installed on a Windows computer. Treat it as a test version until it has.

## 1. Download and install

<!-- DOWNLOAD_LINKS: placeholder release links, to be replaced when the first release is published. -->
| | download | install |
|---|---|---|
| Mac | [Dexterity-Assessment-Mac.dmg](https://github.com/panteaa/dexterity-assessment/releases/latest/download/Dexterity-Assessment-Mac.dmg) (about 180 MB) | Open the file. In the window that appears, drag **Dexterity Assessment** onto **Applications**. |
| Windows | [Dexterity-Assessment-Windows-Setup.exe](https://github.com/panteaa/dexterity-assessment/releases/latest/download/Dexterity-Assessment-Windows-Setup.exe) | Run the file and follow the steps. No administrator rights are needed. |

## 2. Open it the first time

The app is not signed by Apple or Microsoft yet, so the computer asks once whether
to trust it.

- **Mac**: open **Dexterity Assessment** from Applications. When macOS says it cannot
  check the app, press **Done**. Open **System Settings**, **Privacy & Security**,
  scroll down and press **Open Anyway**, enter your password, and press **Open
  Anyway** again.
- **Windows**: if a blue window says "Windows protected your PC", press **More info**,
  then **Run anyway**.

After that, the app opens like any other. The first start of a new version can take
a minute or more before the browser opens. (On macOS 15 and later, right-clicking
the app and choosing Open does not get past this check.)

When the app first reads a folder on an external drive, or in Documents, Desktop or
Downloads, macOS asks for permission. Press **Allow**: the app only reads the
recordings you point it to.

## 3. Set it up

The app opens in the browser. The first time, it shows **Set up the app**:

![The patient list on a first run, with the Set up button](images/first-run.png)

Press **Set up**. The set-up page has two parts.

![The first part of the set-up page, before the hand model files are on the computer](images/install-setup.png)

1. **Hand model files.** Press **Download the model files (67 MB)**. The files come
   from their publishers (Google and OpenMMLab) and are checked against the files the
   software was tested with. On a computer without internet, copy the model files
   folder from a computer where the app is already set up onto a USB stick. Type
   that folder's path under **No internet on this computer? Copy the files from a
   folder** and press **Copy from this folder**. Either way the page then says
   **All model files are on this computer.**
2. **Where the recordings are.** Press **Open Settings** and tell the app where the
   recordings are, as described in [Analyze your first
   recordings](first-analysis.md#2-tell-the-app-where-things-are).

## Quit and open again

The app keeps running when you close the browser tab, so that an analysis can
finish. To quit it:

![The app's top bar with the Quit button](images/install-quit.png)

- press **Quit** at the right of the app's top bar;
- or, on a Mac, right-click its icon in the Dock and choose **Quit**;
- or, on Windows, click its icon next to the clock and choose **Quit**.

If an analysis is running, the app asks first. The finished steps are kept, and the
rest runs when the recording is analyzed again.

To open the app again, open **Dexterity Assessment** from Applications (Mac) or the
Start menu (Windows). If it is already running, this opens it in the browser again.

## Update and uninstall

- **Update**: download the new version. On a Mac, replace the app in Applications;
  on Windows, run the new installer. Settings, model files and results are kept.
  Results made by an earlier version may show as **Out of date**; press **Analyze
  again** to bring them up to date.
- **Uninstall**: on a Mac, drag the app from Applications to the Trash. On Windows,
  open **Settings**, **Apps**, **Dexterity Assessment**, **Uninstall**.

Uninstalling does not delete settings, model files or results, which hold patient
data. They are in:

- Mac: `~/Library/Application Support/Dexterity Assessment`
- Windows: `%LOCALAPPDATA%\Dexterity Assessment`

Delete that folder to remove them, unless the results folder was moved elsewhere in
Settings; then delete that folder too.

## If the app does not start

- **"Dexterity Assessment is already running but does not answer"**: wait a minute and
  open it again; if that does not help, restart the computer.
- **"The settings in ... cannot be used"**: the message names the file and what is
  wrong. Delete that file to start again from the defaults; results are kept.
- **The app cannot reach its server**: the app was quit. Open it again.
- Otherwise, the file `app.log` in the folder above says what happened. It can name
  patients' folders, so share it only as you would share a recording.

## From source

Developers can run the app from a clone of this repository instead: see
[For developers](developing.md).
