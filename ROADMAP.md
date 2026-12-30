# Roadmap

## From a recorded command to a trained policy

The [two-camera conversion](CONVERSION.md) starts with one decision. A command refers to a measured state and two images, each with its own acquisition time. The [recording adapters](INTEROP.md) preserve that evidence across HDF5, LeRobot, ROS 2 and reinforcement learning datasets, including the observation after the final action.

The [annotation workflow](ANNOTATION.md) follows the object through that decision. Two identical command sequences can lead to a stable grasp or a slip. The [paired study](STUDY.md) tests whether correcting timestamps or phase labels changes the outcome when policies train on equal demonstration budgets.

Repeating those experiments requires an exact account of the input recordings. [Versioned conversion](INFRASTRUCTURE.md) checkpoints each verified recording, reconstructs an interrupted run and binds the results to an immutable manifest. A change to one field mapping can now be traced to a specific artifact.

A checkpoint becomes useful across machines when a replacement worker can verify it independently. [Distributed conversion](DISTRIBUTED.md) puts the input snapshot, verified outputs and version manifest in a shared store. A training job can retrieve the same version after the original worker leaves the cluster.

[Streaming and distributed training](STREAMING.md) connects that version to a policy checkpoint. The stream records exactly which training decisions, camera frames and normalization statistics entered the run. Each process owns a disjoint set of shards, and each update accounts for its actual batch size.

[Experiment tracking and model versions](EXPERIMENTS.md) connect each registered policy to its data, settings and training history. A second execution checks the actual batch order, epoch losses and learned weights. This makes it possible to distinguish a behavior change across sessions from a change in the training procedure.

[Policy deployment](DEPLOYMENT.md) follows a registered version into a running service. Matching the action sequence at each decision isolates conversion error. Repeating the same requests after a rollback checks whether the service returns to the original behavior.

[Online monitoring](FEEDBACK.md) follows the same policy into a new recording session. A shift in one camera’s brightness prompts a review of the surrounding commands. Training on the accepted corrections produces a candidate that can be compared with the original policy on separate sessions.

[Language-conditioned policies](VLA.md) connect each demonstration to an operator request. The same held-out frame can now support two questions. How close is the proposed command to the recorded target? Would a different instruction change the action?

An action changes what the robot can observe. The [mobile simulator](SCENARIO.md) separates world motion, sensor geometry and policy decisions. [Closed-loop evaluation](CLOSED_LOOP.md) keeps the person’s path and the robot’s gait signal fixed while changing the steering controller. It records the first loss, any subsequent recovery and the true distance at each reported arrival.

[Failure analysis](FAILURES.md) compares different interruptions on the same path. In one crossing, changing a decision during the outage leaves the path intact. Changing the heading after recovery moves the final stop by 33 centimeters. The replay records when those effects first become visible.

[Sensor timing](LATENCY.md) separates capture, delivery, policy execution and actuation. The comparison now identifies the observations available when a policy starts and the commands that reach the robot before their deadline. Those records can define a training example without using future measurements.

[Closed-loop training data](TRAJECTORIES.md) turns those records into LeRobot episodes. A policy can learn from the preceding observations while a reviewer traces each target back to the original decision. A separate pair of rendered clips isolates how visible movement changes an instruction response.

[Visual perception](PERCEPTION.md) measures missed detections in annotated street footage and distance errors on the held-out simulated path. Suppressing one detection changes the first command at startup. The same intervention a second later leaves every command intact.

[Target identity](IDENTITY.md) follows a designated person among distractors. In a controlled interruption the nearest-person rule issues 12 incorrect approach commands before returning to the right person. The final distance alone hides that error.

## From a failed decision to a closed-loop benchmark

[Policy memory](MEMORY.md) separates a decision from its execution. After a long occlusion, replaying a failed sequence under pursuit still times out. Allowing the policy to use the new observations changes its request at five seconds and leads to a verified arrival.

[Failure mining](MINING.md) closes the loop between evaluation and training. Changing two labels restores arrivals on two reserved paths. The revised policy also searches less often when the person leaves. One of the two paths repeats an observation window from development, which motivates a stricter test of transfer.

The [v3.0 benchmark](BENCHMARK.md) runs each policy in its own copy of the same scene. It connects the first decision difference to a new camera view and a verified physical outcome. Removing the entire session with a repeated input leaves one path with a gain across three seeds. The next experiment needs more independent sessions to measure how often that benefit transfers.

The [v3.1 audit](INTEGRITY.md) also checks validation histories. Both sessions with gains repeat a previous decision window. An additional 360 development trials show how long two different futures can look identical to the policy. This makes the time of the first observable difference an experimental variable.

The [v3.2 paired scenes](OBSERVABILITY.md) hold the screen schedule fixed as a person either stays in the scene or leaves. The robot receives different observations in 136 of 144 development pairs. When the screen clears at four seconds, a 60 ms delay puts the first distinguishing image just beyond the four-second policy call. The next call comes at five seconds.

The [v3.3 search study](SEARCH.md) asks how long the robot should wait for that next observation. A fixed grid, a random sampler and a language model each propose 12 recovery timers per run. Across seven runs they test 34 of the 45 possible timers. The language model meets the eligibility criteria in 27 of 36 attempts, compared with 9 of 36 for random search. On separate validation paths, a timer found by random search achieves the highest clean arrival rate among eligible finalists.

The [v3.4 active perception study](ACTIVE.md) breaks ties between timers by counting how often the policy receives evidence that distinguishes a return from a departure. That evidence reaches the policy in 12 of 12 development pairs, up from 9 of 12. The selected timer produces 60 clean arrivals in 72 validation pairs. Choosing which way to turn from recent sightings adds six arrivals, all in one of four sessions. Changing the timing alone shortens the wait after departure and leaves the arrival count unchanged.

The [v3.5 identity study](REID.md) places a second person on the path the robot expects the target to follow. The robot can wait or turn for a second view when the evidence is uncertain. At the primary confidence threshold of 0.70, turning adds 12 clean arrivals in 44 returns. All 12 gains occur when the target returns near the edge of the image. When two people exchange places behind a screen and the camera views remain identical, the robot leaves the identity unresolved.

The [v3.6 sensor study](FIDELITY.md) asks how much these gains depend on the camera. It fits camera motion to a recorded walk, measures detection errors on annotated video and estimates depth errors against a checkerboard. It then tests the same identity rules under each sensor model and on two new paths.

## Next research question

Can the robot preserve identity across a longer task? The proposed v3.7 study links search, approach, following and inspection in one episode. Track how a missed sighting during one stage affects the next and measure whether the robot can recover before the task ends.

[Guide](GUIDE.md) · [Release history](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
