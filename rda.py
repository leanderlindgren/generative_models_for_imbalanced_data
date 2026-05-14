import numpy as np
import pandas as pd
from rda_estimators import CV_regularize_covariance
from lda import LDA
from qda import QDA
from types import NoneType

class RDA(QDA):
    def fit(self, data: pd.DataFrame, folds: int = 1):
        super().fit(data)

        self._regularize(data, folds)

    def copy_from(self, qda_model: QDA):
        self.mu_0 = qda_model.mu_0.copy()
        self.mu_1 = qda_model.mu_1.copy()
        self.sd_0 = qda_model.sd_0.copy()
        self.sd_1 = qda_model.sd_1.copy()
        self.R_0 = qda_model.R_0.copy()
        self.R_1 = qda_model.R_1.copy()
        self.pi_Y = qda_model.pi_Y

    def _regularize(self, data: pd.DataFrame, folds: int = 1, R = None, sd = None):
        alpha, gamma = CV_regularize_covariance(data, folds)
        self.alpha_gamma = np.array([alpha, gamma])
        sd_1 = self.sd_1
        R_1 = self.R_1
        I = np.identity(R.shape[0])

        if isinstance(R, NoneType) and isinstance(sd, NoneType):
            lda = LDA()
            lda.fit(data)
            sd = lda.sd
            R = lda.R

            self.sd_1 = alpha*sd_1 + (1-alpha)*sd
            self.R_1 = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)
        else:
            R = R.copy()
            sd = sd.copy()

            self.sd_1 = alpha*sd_1 + (1-alpha)*sd
            self.R_1 = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)