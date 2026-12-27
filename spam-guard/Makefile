# Project commands
# make data, make train, make evaluate, make predict MESSAGE="..."

.PHONY: data train eval predict

data:
	python -m spamguard.dataset

train:
	python -m spamguard.modeling.train --model logreg --save

eval:
	python -m spamguard.eval

predict:
	python -m spamguard.modeling.predict "$(MESSAGE)"
