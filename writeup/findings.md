## results
The models did a lot better than the baselines. The best one, gradient boosting, named the right instrument for 60.8% of the single-instrument test clips, with an average score per instrument (macro-F1) of 0.41. Always guessing voice got 22.6%, and my hand-written rules got 17.3%, which is actually worse than guessing. I wrote those rules once from general knowledge of how instruments sound and never tuned them, so a more careful rule list would probably do better. Still, a handful of brightness and noisiness cutoffs can’t separate instruments whose sounds overlap a lot, and that’s where the rules fall apart. That overlap is exactly what the models are able to learn from examples.

The three machine-learning models ended up fairly close to each other (55% to 61% accuracy). Logistic regression actually scored a touch higher than the one I picked, but not by enough to call it a real difference. I went with gradient boosting because it came out on top when I compared the models before looking at the test music, and I stuck with that instead of switching to whichever model happened to win afterward. It’s also a nice echo of the lecture point that complex models don’t always beat simple ones. If I were actually going to use this, logistic regression would be a perfectly reasonable pick, since it’s simpler and scored about the same.

More than half the test clips have several labeled instruments, so there isn’t one right answer for them. Across all 2,874 test clips, including those, the model’s top guess matched one of the labeled instruments 70% of the time.

## failures
The model does well on the common instruments: acoustic guitar, electric guitar, piano, violin and voice each scored around 0.70 to 0.75 out of 1. The wind instruments are where it struggles. It almost never got clarinet right, and flute, trumpet and saxophone all scored below 0.20. My guess is that sustained, breathy sounds from different instruments are easy to mix up, but I haven’t tested that.

One caution: the test set only has 6 single-instrument saxophone clips and 11 trumpet clips, so the scores for those two are mostly noise.

## data
More training data helped, but not enough. Going from 10% of the training songs to all of them lifted the test score from 0.28 to 0.38, and the curve was starting to level off. What stood out more was the gap: the model did noticeably better on songs held out from the training collection (0.52) than on the official test music (0.38), and that gap didn’t shrink as I added data. In lecture terms, some of the error is just the model not having seen enough, and some of it is a gap more data doesn’t fix. That points to the test music being different from the training clips in some way that matters, like having several instruments playing at once, and not just to me running short on data.

## limits
One more thing I found: when I checked the files, 68 pairs of training clips turned out to be identical, and 9 of those pairs carry different instrument labels. That’s about 2% of the training data. It could make the scores I used to pick a model a little optimistic, but none of those files show up in the test set, so the test scores aren’t affected.

## conclusion
Overall, a model can learn to recognize common instruments in real music far better than guessing or simple rules can. It named the right instrument about 61% of the time on music it had never heard, doing well on guitar, piano, violin and voice and poorly on clarinet, flute, trumpet and saxophone.

That’s not reliable enough to trust without a check, so I’d see it as useful for rough, large-scale tagging where a few mistakes are cheap, not for anything that needs every label to be right. More data helped but didn’t close the gap to unseen music. If I kept going, I’d add more varied training examples, especially wind instruments and clips with several instruments playing, and try a model that learns directly from the audio.
