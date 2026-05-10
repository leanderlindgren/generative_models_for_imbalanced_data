import numpy as np
import pandas as pd
from rda_estimators import CV_regularize_covariance
from lda import LDA
from qda import QDA

class RDA(QDA):
    def fit(self, data: pd.DataFrame, folds: int = 1):
        super().fit(data)

        alpha, gamma = CV_regularize_covariance(data, folds)
        self.alpha_gamma = np.array([alpha, gamma])

        sd_1 = self.sd_1
        R_1 = self.R_1
        lda = LDA()
        lda.fit(data)
        sd = lda.sd
        R = lda.R
        I = np.identity(R.shape[0])

        self.sd_1 = alpha*sd_1 + (1-alpha)*sd
        self.R_1 = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)