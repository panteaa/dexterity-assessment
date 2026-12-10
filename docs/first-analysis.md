# Analyze your first recordings

This page takes you from a newly installed app to the first scores. The pictures
show DEMO_01, a demonstration session of an adult, not a patient, with one
recording of each test.

## 1. Start the app

Start the app as described in [Install and start the app](install.md), including
its set-up page the first time. The app opens in your web browser and runs on this
computer only; nothing is sent anywhere.

Until it knows where the recordings are, the patient list says so:

![The patient list before a data folder has been chosen](images/no-data-folder.png)

Press **Open Settings**.

## 2. Tell the app where things are

![The Settings page with a data folder, a results folder, the model files folder and the two cameras found in the recordings](images/settings.png)

1. Under **Where the recordings are**, type the full path of your data folder in
   **Add a folder** (for example `/Volumes/ClinicDrive/Recordings` on a Mac or
   `D:\Recordings` on Windows) and press **Add**. This is the folder that holds one
   folder per patient ([Record a session](recording.md#where-the-files-go)). The app
   only reads from it.
2. Under **Where results are stored**, check the **Results folder**. Results,
   preview videos, and everything you enter are kept there.
3. Under **Hand model files**, check that it says **all model files are in the saved
   folder**.
4. At the bottom of the page, under **Reviewer**, type **Your name**. It is stored
   with every correction and note you save, and signs the reports.

   ![The bottom of the Settings page: the optional language model, the reviewer's name and the Save button](images/settings-reviewer.png)

5. Press **Save settings**. The app says **Settings saved** and shows **found** next
   to the data folder.
6. Under **Cameras**, the cameras found in the recordings are now listed by serial
   number. Nothing has to be set there. **Reference camera** can stay at **The one
   whose serial number comes first**. If you choose another, do it before the first
   analysis and keep it from then on: a change makes the recordings analyzed earlier
   out of date. **Name (optional)** shows a short name, such as A or left, in place of
   the serial number. If you change either, press **Save settings** again. To find
   out which serial number belongs to which camera, see [Tell the app about the
   cameras](camera-setup.md#tell-the-app-about-the-cameras).

The other settings can stay as they are. **Local language model (optional)** is off
unless you choose a model; the app is complete without it. What it adds is described
in [The report and the chat](assistant.md).

## 3. Open a patient

Click **Dexterity assessment** at the top left to go to the patient list. Each
patient folder is one row; **Still to analyze** says how many recordings are
waiting. Type part of a name or number in **Find a patient** to narrow the list.

![The patient list with one patient whose three recordings are not analyzed yet](images/patient-list.png)

Click the patient's name.

## 4. Analyze

The patient's page opens on its **Recordings** tab, which lists every recording by
day and time, with its test.

![A patient's page before analysis, with the button that analyzes everything waiting](images/patient-not-analyzed.png)

Press **Analyze everything that is waiting** (1), or **Analyze** on one row.

One recording is analyzed at a time. The **Score** column shows how far each one
has got, and the top bar shows what is running:

![The first recording being analyzed while the other two wait their turn](images/patient-analyzing.png)

The analysis takes about ten minutes per minute of recording. On the laptop these
pictures were made on (Apple M4, 16 GB, with other work running), a 26-second
recording took 4 minutes, and the three demonstration recordings, 2 minutes in all,
took 21 minutes. The analysis continues if you close the browser window or open
other pages, as long as the app itself keeps running.

If a step fails, the recording says so in a plain sentence, for example that the
disk the results are kept on is full or that the model files cannot be read. Rest
the pointer on the sentence for the technical detail, and see
[Troubleshooting](troubleshooting.md) for what to do.

## 5. See the scores

When a recording is done, its score appears with its status: here **≈ 47 blocks
estimated**. Click the time of a recording to open it.

![The patient's page after analysis, with a score for each recording](images/patient-analyzed.png)

The other tabs of the page (**Overview**, **Trends**, **Compare**, **Report**,
**Chat**) are for looking across recordings. The next page describes them, along
with the recording's own page.

Next: [Read and correct a result](reading-results.md).
