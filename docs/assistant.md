# The report and the chat

The app can write a report about recordings and answer questions about them. Both
are on the patient's page (tabs **Report** and **Chat**, for the recordings in
scope) and in the **Assistant** panel of a recording (for that recording).

Both work without any language model. A language model running on this computer is
optional. This page explains what it adds and what it is never allowed to do.

> Research software, not a medical device. A report or an answer can be wrong. Check
> it against the recording before it goes into a patient's record.

## The report

![The Report tab of a patient's page: the software's findings, the closing part written by the language model, and the check](images/patient-report.png)

1. Choose the recordings: on the patient's page, check them and press **Write
   report**; on a recording, press **Assistant**.
2. Choose the format (1). The findings are the same in each; the layout differs:

   | format | sections |
   |---|---|
   | **SOAP** | Subjective (what you typed: your notes and marks), Objective, Assessment, Plan |
   | **DAP** | Data, Assessment, Plan |
   | **Narrative** | Findings, Interpretation |
   | **Bullets** | Findings, Assessment, Next steps |

   A report about one recording also has a short **Range of motion** section after
   the findings: the wrist's two angles, the turn of the palm, the thumb-index web
   angle and the fingers' knuckles. The other joints are on the Range of motion tab
   of the recording. A report about several recordings leaves the section out,
   because it makes the report long. Check **Include range of motion** to add it
   for each recording. The app remembers the choice.

   ![The Assistant panel of a recording with the report about that recording](images/assistant-report.png)

3. Read it. Click a sentence to go to what it is about: the moment in the video, or
   the measure. Rest the pointer on a sentence for the detail it leaves out (how
   many values a number summarizes, why a value is estimated).
4. **Edit** lets you change the text. Your version is kept for these recordings and
   this format, and is marked **Edited by you**; the software does not check what
   you wrote. **Generate again** writes a new report and, after asking, removes
   your version.
5. **Copy** copies the report as plain text, **Download** saves it as a text file,
   and **Print** prints only the report, with a line to sign. It is signed with the
   name set in Settings and the date.

### What the software writes

Everything, unless you ask for the language model. The findings are sentences
written by code from the results, the same every time. For each recording they
cover its test and hand, how the test ended, the score, the main measures, what
limits trust in the score, and your note and marks. Every value comes with its unit
and, unless its status is "measured", its status (estimated, unreliable). With
several recordings of the same test and hand, the findings begin with how the score
changed.

The closing part (assessment and plan, or interpretation) is also written by code.
It covers what each score is and how it changed, what to look at in the recordings
(for example the timed trial of a score that is estimated), and which test would
have to be recorded again before a change can be established. It judges nothing
beyond the direction of a score.

### What the language model writes

Only the closing part, and only if you check **Use the local language model** (2).
The box is shown when a model is chosen in Settings and its program is running. The
part is then labeled **Written by the language model** with the model's name (3).

The model receives fixed instructions, the software's findings and the software's
own draft of the closing part. In these, the recordings are called "recording A",
"recording B". The model gets no patient name, no recording name, no date, and
nothing you typed.

### The check

Under the report, one line says what happened (4):

| line | meaning |
|---|---|
| **Check passed** | The model's text is shown. Every number in it is one the findings give for that recording, under the same name and with its status word; nothing was added about diagnosis, cause, prognosis, treatment or reference values; each plan item is something to look at in the recordings or to record next time. |
| **Checked: 1 sentence removed** | The model's text is shown without the sentences that nothing in the findings supports, and the line says how many were taken out. A sentence of the assessment is kept when its words are words of the findings for the recording it names. A plan item is kept when it points at what the software's own plan points at, or at something the findings flag for that recording (a value that is estimated, unreliable or unavailable, a reason, a check that could not be made). If no plan item is left, the plan is the software's own and is headed as such. |
| **Check: wording replaced** | The model's text failed twice and is not shown. The closing part is the software's own wording, and the line says why. |
| **Check skipped** | No model wrote any part: it was not asked, or could not be reached. |
| **Edited text: the software has not checked your wording.** | You edited the report. |

"Check passed" is shown only when the model's text is kept exactly as the model
wrote it.

The check compares words and numbers. If the model makes up a plan item for a
measure whose status is "measured" (to check its "reliability", say), the item is
removed, because nothing in the findings flags that measure. The same item about a
measure the findings report as estimated or unreliable is kept. The check still
cannot tell whether a sentence built from the right words and numbers says
something the results do not support. Read the model's part as a draft.

## The chat

![The Assistant panel of a recording with the chat: an answer, a question that is not answered, and the notice under the question box](images/assistant-chat.png)

1. Type a question about the recordings in scope and press **Send** (or Enter), or
   pick one of the suggested questions. A question can be up to 500 characters.
2. Read the answer. **Facts used** lists the software's sentences it is based on, and
   the line under the answer says who answered: the software itself or the language
   model. **View updated** means the page moved to what the answer is about (a
   measure, a joint, a recording).
3. The last 40 turns of the conversation are kept with the patient's results on
   this computer, not in the browser. **Clear**, above the conversation, removes
   them.

Only the conversation scrolls. The question box stays at the bottom of the panel,
and the newest answer is scrolled into view unless you have scrolled up to read an
earlier one. Once a conversation has started, the suggested questions collapse into
the line **Suggested questions**. The line under the question box ("Stays on this
computer. Leave names out.") is the short form of [What is sent to the model, and
where](#what-is-sent-to-the-model-and-where); rest the pointer on it for the full
text.

### What it answers

Questions about what was measured in the recordings in scope: scores, measures,
joint angles, how they changed between recordings, what limits trust in a result,
what a measure means.

Without a language model, the answer lists the software's sentences that match the
question. With one, the model words the answer from those sentences, and the answer
is checked the same way as the report: every number must be one the software gave
it, with its status word. An answer that fails twice is replaced by the software's
sentences, or the chat says that the reply was not shown.

### What it refuses

These are refused by code, before anything is sent to a model, and shown as **Not
answered**:

- a diagnosis, a cause, a prognosis, advice on treatment, or whether a result is
  normal ("Is that normal for a nine-year-old?"). The software has no reference
  values;
- questions about other patients or groups of patients;
- text worded as an instruction to the assistant rather than a question.

### What is sent to the model, and where

- **It stays on this computer.** The model must run on this computer: the app
  refuses any address that is not this computer, and any model that runs on its
  maker's servers. Nothing is sent over the network.
- **What the software sends**: fixed instructions, the definitions of the measures
  in question, and its own sentences about the recordings in scope. In these the
  recordings are "recording A", "recording B": no patient name, no recording name,
  no date, and nothing you typed into a note, a mark or a score.
- **Your question is sent too**, and so are the last few questions and answers of
  the conversation. The software takes out the patient's and the recordings' names
  as it knows them, but it cannot recognize any other name. **Leave
  names and other identifying details out of your questions.**

### Limits

- The answer can miss the point of the question. The software picks its sentences
  by the words of the question ("how fast" is answered from the peak speed), and it
  can pick ones you did not mean. Look at **Facts used**, and at the recording.
- When the software lists its own sentences, it shows at most six, those closest to
  the question, and says how many more there are. Name the measure or the recording
  to get the others.
- Some questions are always answered by the software itself, not by the model:
  which measures changed most, which values are estimated or unreliable, which
  pegs, blocks or turns took longest, and what limits trust in a recording.
- With many recordings in scope there can be more sentences than the model can take
  at once. The chat then says so and lists the software's sentences instead.
- The chat knows only the results of the recordings in scope. It has not seen the
  videos.

## Setting up the optional language model

The app uses [Ollama](https://ollama.com), a separate program that runs language
models on this computer. Installing it and fetching a model use the internet once;
neither is done by the app.

1. Install Ollama and fetch a model with it.
2. In the app, open **Settings**. Under **Local language model (optional)**, check
   that the line under **Address of the language model program** says it answers,
   choose the model under **Model**, and press **Save settings**. **Off** switches
   it off again.

The pictures on this page were made with the model qwen3:8b; a report's closing part
or an answer took 5 to 20 seconds on the laptop used. Other models have not been
tried with this version.
