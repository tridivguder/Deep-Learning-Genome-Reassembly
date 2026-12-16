# Prompts used in this project (in order)

This file has three parts.

1. **Part A: the real task prompts**, copied word for word from the session record (13 Nov to 29 Nov 2026). About 130 of the 133 messages in that period were terminal output pasted back, so only the instruction messages are listed. They are spoken-style and unedited. Work before 13 Nov happened in earlier chats that are not available to me here, so it is missing.
2. **Part B: reusable structured prompts.** These are *reconstructed* by me from how the work was actually done. They were not written or used before. Treat them as templates, and fill in the brackets.
3. **Part C: habits that made the prompts work.**

---

## Part A: the real prompts

### A1. Reviewer feedback on the 29-page report (pasted as the prompt, so Claude fixes each point against the real code)
*2026-11-13*

> I reviewed the updated 29-page document. It is more complete, and the added explanations, depth-wise results and MEGAHIT comparison have improved it considerably.
> Only these crucial changes remain:
> 1. Clarify the cross-validation procedure (Section 1.2).
> You say that a test unitig never comes from a region the model trained on. Clarify whether the complete graph remains available during training while only the labels of the held-out blocks are excluded, or whether the held-out regions are also removed from the graph. These are different evaluation settings. Verify this from the actual code before describing it.
> 2. Make the MLP vs GNN comparison fair (Sections 7.1 and Headline Outcomes).
> The MLP result is from a fixed split, whereas the headline GraphSAGE result is from five-fold block CV. Don't present these as a direct comparison. Ideally, include the MLP block-CV result; otherwise, explicitly state that the results use different evaluation protocols.
> 3. Verify the 21x assembly numbers (Section 7.2).
> The paragraph says the learned join veto and read support bring the 21x result to 74 and then 58 misassemblies. However, the earlier section reports 74 misassemblies for the learned join scorer, apparently in the 42x experiment. Verify which depth the 74 belongs to and correct the paragraph accordingly.
> 4. Separate wrong-join counts from QUAST misassembly counts (Section 4.2.4).
> You report 65 wrong joins for model + rules and 498 for rules alone, while the assembly section reports different misassembly counts. Explicitly state that these are counts of verifiable wrong joins, if that is what they represent, and distinguish them from QUAST misassemblies.
> 5. Correct the explanation of the 7x graph (Section 1.2).
> The statement that the more fragmented 7x graph has more unitigs reaching the 64 bp labelling minimum needs verification. Fragmentation alone does not establish that more unitigs pass the minimum length. Reword this using the actual unitig-length statistics.
> 6. Separate ECE and Brier score (Section 6.1).
> The table currently says “ECE / Brier” but reports 0.002, which is identified elsewhere as ECE. Rename it ECE unless you have also calculated and can report the Brier score separately.

### A2. Bring a new chat up to speed with an exported summary, then ask for a correctness audit
*2026-11-15*

> This is the complete conversation details that were done in another chat of the same project. But since you didn't remember anything over there, there were a lot of mistakes going on, and the current transfer collab is going on in collab, and still it is taking a lot of time. I'm not able to understand why. I thought that this would be a faster. So now, as you know everything what I want from this EMD file, which contains all the conversation from that chat, now analyze this carefully and let to know whatever was done in that chat was right or no.

### A3. Ask for exact commands when a file is missing
*2026-11-15*

> graph_42x_cov70_cv_base_preds.csv - I don't have it. I have pasted the four `*_xfer_*_preds.csv` files from `transfer_results` into `~/work/cv_results,`what are the commands to run?

### A4. Ask to follow a long job's progress
*2026-11-15*

> I want to check the progress, such that i can understand it too.

### A5. Ask for a command that was lost
*2026-11-15*

> Could you give the command to make the zipped file, I have lost that command.

### A6. Free disk space without deleting anything important
*2026-11-15*

> My C drive has become completely full, so now I have to uninstall few things from uh, Ubuntu, like whatever we have created for this project. So what do you suggest?
>
> [terminal output of du pasted here]
>
> These are the current folders. You already know what each has and what can I delete, I will delete using the rm -rf <folder_path> command on ubuntu terminal(wsl), help me out so that I don't delete important ones by mistake.

### A7. Decide whether an extra comparison is worth running
*2026-11-17*

> The fairest extra comparison would be retraining metaMIC on this assembly with contig labels (`metaMIC train`). It would show whether metaMIC’s gap comes from the short-insert library or from its approach. - A yes from my side if this also provides good results in less time.

### A8. Map our work to the research gaps of recent papers
*2026-11-18*

> So till now which have filled which Research gaps from recent 2025-26 paper? Let us discuss that first.

### A9. Close the cheap remaining gaps
*2026-11-18*

> Shall we also close final gaps which are cheap

### A10. Create a separate gap document (table of papers, then gap / how we solved it / results per paper)
*2026-11-18*

> I shouldn't attach anything to the from reads to genome, gene, and non-human genome assembly document. Like this, I should create a separate document called as uh, research gaps on what identified or what to say, whatever you can keep, like what we have solved. Four very recent papers, 25, 26, like create a table in which give the uh, title of the paper, year, and Hello. link to that paper. Like it should be actually a conference or research paper or any good paper, and like for then below that point by point, point one, the first paper, and what was the its research gap, and how we have solved it, and the results, like what approach we got, like that for each four of the papers.

### A11. Find a peer-reviewed paper we could contribute to
*2026-11-18*

> I am not sure if the two preprints would be accepted or not. So could you just research on at least one more yeah, a peer-reviewed paper which aligns with our project and like we can contribute in it? Or the best situation would be that we have already contributed into it, but we are unaware of it.

### A12. Add the paper, and judge how close a second paper is
*2026-11-18*

> Add Stash to the doc as fifth paper, what is this GraSSRep, how close is this to us, that is if we have significantly contributed to its gaps then 2024(1 year gap) won't matter.

### A13. Presentation: discuss the outline first, build only after approval
*2026-11-18*

> Now I have my presentation tomorrow where I have to explain this DL project in detail, and the template should be the same KLE Tech template. Like make it like just like the previous PPT that you created for this project, but the content should be fresh now. Now it should like a proper structured way. Like it should have the complete methodology and all, and results, everything, like all the important things in detail. Like let there be a mini slides, no worries. And also most importantly, the uh, research gaps, the papers, so that we could concentrate on that also properly. Before we jump into the making of the PPT, let us first discuss what things should be there, like what titles, what contents, in which order, what sequence, how many slides, all those things. And then you can start with the PPT as soon as I say okay.

### A14. Answer the outline questions (time, scope, what to drop, what to add)
*2026-11-18*

> 1. 15 minutes
> 2. No parallel computing for this review.
> 3. Compact table with a single slide per paper only for the top three
> 4. No need of earlier ecoli work, chr21/22 work.
> 5. Okay, but confusion matrix is also required.

### A15. Give the previous deck as the template and say go
*2026-11-18*

> This is just the previous review ppt that you have given, follow the same theme, logo, initial slide of team details. 
>
> Okay, start with the creation of the ppt.

### A16. Write a handoff file so a collaborator's Claude can continue the project
*2026-11-29*

> Now I should be sending him some additional info, as like he would be using the uh, uh, Claude Pro and like getting access to the repository, which hopefully I believe in you. It contains all the things required for him to optimize it to further extents. Like, and first of all, like in like what all he can try next to optimize it, and what and all to do, like a proper everything. You have given a claude.md, okay, that is fine, like that is very short, weird. I don't know how it would help him, but for now I need one more md file which could like help him know like what he could do to the fullest, as he has Claude Pro. Like he can do many more things, add many more stuff into it, and optimize it to a better extent. So I would require all the info in a .md file, which I could send it to him, and he can attach that to the Claude Pro.

### Not listed as prompts but part of the same work

These tasks were given earlier in the session and I only have my notes, not the exact words (paraphrased):

- The professor's ask: find 3 to 4 recent (2025-26) papers, state each paper's research gap, say whether our project addresses it, how feasible it is, and implement some gaps for real. Chosen order: cross-depth transfer first, then the metaMIC head-to-head.
- Finish and interpret the 7x and 42x transfer assembly runs.
- Run metaMIC on the MEGAHIT multi-k contigs and fix every install and run problem.
- Free C: drive space (clean-up, then diskpart compaction of the WSL disk).
- Everything else in the session was the user pasting terminal output so Claude could read it and give the next command.

---

## Part B: reusable structured prompts (reconstructed templates)

Replace the [brackets]. Keep the sections: each one removes a mistake we actually made.

### B1. Start a new chat on this project
```text
Context: [one-paragraph project summary]. Attach: [CLAUDE.md, HANDOFF_NEXT_STEPS.md, results/ tables].
Task: do NOT change code yet. (1) Summarise the project in five lines. (2) List what you would check first and which files you would read. (3) State any rule from the attached files that could block the task.
Rules: the reference is used only for labels and evaluation; compare assemblies at matched N50; block CV only; no claim without the protocol.
Wait for my go-ahead.
```

### B2. Verify before you write (fix reviewer comments)
```text
Reviewer comment: [paste one numbered comment].
Do this in order: (1) find the code or result file that produced the statement; (2) quote the exact lines or numbers; (3) say whether the statement is right, wrong or unverifiable; (4) only then propose the corrected sentence.
Never infer from memory. If two numbers could belong to different depths or protocols, say which depth and which protocol each one belongs to.
```

### B3. Run a long job on my laptop (WSL) and let me follow it
```text
Goal: [what to compute], on [data], output to [folder].
Give: (1) one command block I can paste; (2) run it with setsid nohup so it survives closing the terminal; (3) a short progress command that I can repeat; (4) how to tell it is finished; (5) what to do if it fails (memory, disk). Commands must be for WSL2 Ubuntu in the [conda env]. If it will take hours on CPU, give Colab code instead.
Before running, say how much disk it will use and what it will overwrite.
```

### B4. Compare our method with a published tool fairly
```text
Tool: [name and repo]. Data: [contigs/reads]. Reference: [genome].
Rules: (1) run it on exactly the same input as ours; (2) sweep its main thresholds, not only the default; (3) report misassemblies against N50 for every setting (matched N50), plus base-error rates; (4) say what the tool cannot reach (length limits, library type); (5) add an oracle upper bound to show whether retraining could close the gap; (6) state what you did NOT run.
Fix install problems one at a time and tell me the exact error each time.
```

### B5. Research gaps from recent papers
```text
Find [3-6] peer-reviewed papers from [years] on [topic]. For each: title, year, venue, link you actually opened.
Then, only from the paper's own text, quote the limitations or future work that the authors state. Do not guess gaps.
For each gap say: addressed by us (with the result), partly addressed, or not addressed. Mark preprints as preprints. If you could read only the abstract, say so.
Output: a table of the papers, then per paper: gap, how we addressed it, result. List unaddressed gaps separately.
```

### B6. Free disk space safely
```text
Disk is full. Here is du output: [paste]. Tell me, folder by folder, what it is, what created it, whether it can be regenerated, and whether a result I still need depends on it (give a verdict: delete / keep / ask). Do not guess: use the scripts and logs to check. Give rm commands only for the folders marked delete. Then give the steps to shrink the WSL disk (vhdx) from Windows.
```

### B7. Slides: outline first, then build
```text
Presentation: [topic], [N] minutes, template = [attached file].
Step 1: propose the slide list (title, content, order, count) and ask me what to cut or add. Build nothing yet.
Step 2: after I say 'okay', build every slide on the template; keep logo, team slide and footer. Include charts and confusion matrices drawn from the project tables. Put speaker notes on each slide. Do a visual check of every slide and fix overflow.
```

### B8. Hand the project to a collaborator
```text
Write a markdown file for a collaborator who has not seen the project and will use Claude on the repo. Include: goal, data, pipeline, evaluation protocol, measured results (table), what was already tested and failed, ranked next steps (with evidence, files, success test), pitfalls we hit, environment, which script does what, and working rules. Mark guesses as guesses.
```

---

## Part C: habits that made the prompts work

- Paste the real error or output, not a description of it. Most progress in this project came from that.
- Ask for the outline or plan first on big tasks, answer its questions, then say "okay".
- Name the protocol in the prompt (matched N50, block CV, seeds). Without it the numbers are not comparable.
- Make the model say what it did not verify or did not run.
- Re-attach the summary or handoff file in every new chat. A chat without it repeats old mistakes.
- Keep one prompt per experiment, and save its exact command and output file names.
