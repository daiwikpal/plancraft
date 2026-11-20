# Technical handoff

Historical initial handoff: implementation has since progressed to SFT and GRPO. For current execution use `handoff_model_C.md` and `grpo_pace.md`; for remaining experiments use `final_project_plan.md` and `status.md`. Checkpoints/training artifacts live on PACE.

The supplied conversation requests repository infrastructure, expert data generation, A/B/C training interfaces, shared evaluation, and feasible verified baselines. Report writing is explicitly deferred. The attached proposal describes the experiment; its reported counts and timing are targets to verify, not results of this repository. The milestone PDF is a grading reference, not an instruction to draft or submit a report. The template ZIP was inspected and left unchanged.

Model workstream: consume condition exports, train Qwen2.5-VL-3B with LoRA, and implement a model adapter for shared evaluation. B emits numeric slot-state JSON followed by `Action:`; adapters must strip reconstruction text before executing the action. C uses the same backbone without image inputs. Preserve loss masking and use validation for hyperparameters, never test.

Remaining scientific work: zero-shot Qwen baseline; LoRA training; detector-to-LLM comparison if resources permit; five-seed model evaluation; uncertainty estimates; perception-gap comparison between matched B/C runs; deeper failure classification; synthetic reading augmentation. GRPO is a later stage. Simulator controls alone do not establish VLM performance. The installed upstream package contains the 117-task `test.small` subset and explicit `unseen_in_train` labels for the 128-task subgroup.

GitHub: the current remote is https://github.com/hbogdanov/plancraft.git. This implementation does not create a second repository. A collaborator invitation requires the teammate's GitHub username. No license has been assigned to original project code without contributor agreement; upstream dependencies retain their own licenses.
