import numpy as np
import pandas as pd

def kfold(
        data: pd.DataFrame,
        folds: int,
        rng: np.random.Generator = np.random.default_rng()
    ) -> list[pd.DataFrame, pd.DataFrame]:
    class_0 = data[data["y"] == 0]
    class_1 = data[data["y"] == 1]

    CV_validation = []
    ind_0 = np.array_split(
        rng.choice(
            range(class_0.shape[0]),
            size=(class_0.shape[0],),
            replace=False
        ),
        folds
    )
    ind_1 = np.array_split(
        rng.choice(
            range(class_1.shape[0]),
            size=(class_1.shape[0],),
            replace=False
        ),
        folds
    )

    for i in range(folds):
        cv_0 = class_0.iloc[ind_0[i]]
        cv_1 = class_1.iloc[ind_1[i]]
        CV_validation.append(pd.concat([cv_0, cv_1]))

    CV_training = []
    for i in range(folds):
        for j in range(folds):
            if i == j:
                continue
            if len(CV_training) < i+1:
                CV_training.append(CV_validation[j])
            else:
                CV_training[i] = pd.concat([CV_training[i], CV_validation[j]])

    return CV_training, CV_validation