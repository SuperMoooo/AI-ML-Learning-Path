# Project commands
# make data, make train, make evaluate, make predict MESSAGE="..."

.PHONY: data train evaluate predict

data:
	python -m spamguard.dataset

train:
	python -m spamguard.modeling.train --model logreg --save

evaluate:
	python -m spamguard.evaluate

predict:
	python -m spamguard.modeling.predict "$(MESSAGE)"
