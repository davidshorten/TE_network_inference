import pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
import sklearn.metrics
import sys

run_index = int(sys.argv[1])

CONNECTIONS_FILE_NAME = ["connections_LIF_lesscorrelated2_1.pk",
                         "connections_LIF_lesscorrelated2_1.pk",
                         "connections_LIF_morecorrelated2_1.pk",
                         "connections_LIF_morecorrelated2_1.pk"]

RESULTS_FILES_PREFIX = ["results/inferred_sources_target_lesscorrelated2_0.5_",
                        "results/inferred_sources_target_lesscorrelated2_0.5_",
                        "results/inferred_sources_target_morecorrelated2_0.75_",
                        "results/inferred_sources_target_morecorrelated2_0.75_"]

RESULTS_FILES_PREFIX_GLM = ["results/inferred_sources_target_GLMAR_lesscorrelated2_",
                            "results/inferred_sources_target_GLMAR_lesscorrelated2_",
                            "results/inferred_sources_target_GLMAR_morecorrelated2_",
                            "results/inferred_sources_target_GLMAR_morecorrelated2_"]

CONNECTIONS_FILE_NAME = ["connections_LIF_lesscorrelated2_1.pk",
                         "connections_LIF_lesscorrelated2_1.pk",
                         "connections_LIF_morecorrelated2_1.pk",
                         "connections_LIF_morecorrelated2_1.pk",]

USE_NORMAL_DIST = [False, True, False, True]

SAVE_PREFIX = [["plots/ROC_lesscorrelated_", "plots/funcROC_lesscorrelated_"],
               ["plots/ROC_lesscorrelated_norm_", "plots/funcROC_lesscorrelated_norm_"],
               ["plots/ROC_morecorrelated_", "plots/funcROC_morecorrelated_"],
               ["plots/ROC_morecorrelated_norm_", "plots/funcROC_morecorrelated_norm_"]]



NUM_SURROGATES_PER_TE_VAL = 1000
NUM_TARGETS = 50
SOURCES_PER_TARGET = 5
NUM_TARGET_SPIKES = 500
REP = 1

cons = pickle.load(open(CONNECTIONS_FILE_NAME[run_index], 'rb'))

def cons_to_matrix(cons, num_targets):
    connectivity_matrix = np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = np.bool)
    for con in cons:
        connectivity_matrix[con[0], con[1]] = 1
    return connectivity_matrix

connectivity_matrix = cons_to_matrix(cons, NUM_TARGETS)


num_negatives = 0
num_positives = 0
cutoffs_full = []
cutoffs_func = []
for target in range(0, NUM_TARGETS):
    candidates = np.arange(0, 50, dtype = np.intc)
    candidates = np.delete(candidates, target)
    #print("target", target)
    file_name = RESULTS_FILES_PREFIX[run_index] + str(NUM_TARGET_SPIKES) + "_" + str(REP) + "_" + str(target) +".pk"
    cand_file = Path(file_name)
    if not cand_file.is_file():
        print("file not found:", file_name)
        pass
    else:
        #print(file_name)
        num_positives += 5
        #print(num_positives)
        num_negatives += 44
               
        results_file = open(file_name, 'rb')
        res = pickle.load(results_file)
        surrogate_vals_at_each_round = pickle.load(results_file)
        TE_vals_at_each_round = pickle.load(results_file)


        # First do the functional cons
        TE = TE_vals_at_each_round[0]
        surrogates = surrogate_vals_at_each_round[0]
        debiased_TE = TE - np.mean(surrogates, axis = 1)
        #print(len(debiased_TE))
        debiased_surrogates = surrogates - np.atleast_2d(np.mean(surrogates, axis = 1)).T

        sorted_surrogates = np.sort(debiased_surrogates, axis = 1)

        for source_index in range(len(debiased_TE)):
            p_val = 0
            if USE_NORMAL_DIST:
                mean = np.mean(sorted_surrogates[source_index, :])
                std = np.std(sorted_surrogates[source_index, :])
                p_val = 1 - norm.cdf(debiased_TE[source_index], loc = mean, scale = std)
                cutoffs_func.append((p_val, target, candidates[source_index], (debiased_TE[source_index] - mean)/std, sorted_surrogates[source_index, :]))
            else:
                p_val = 1 - (np.searchsorted(sorted_surrogates[source_index, :], debiased_TE[source_index]) / NUM_SURROGATES_PER_TE_VAL)
                cutoffs_func.append((p_val, target, candidates[source_index]))


        # Now do the full sim

        for round in range(len(surrogate_vals_at_each_round)):
            TE = TE_vals_at_each_round[round]
            surrogates = surrogate_vals_at_each_round[round]
            debiased_TE = TE - np.mean(surrogates, axis = 1)
            debiased_surrogates = surrogates - np.atleast_2d(np.mean(surrogates, axis = 1)).T
            sorted_surrogates = np.sort(debiased_surrogates, axis = 1)
            sorted_TE_indices = np.argsort(debiased_TE)
            index_of_max_candidate = sorted_TE_indices[-1]
            samples_from_max_dist = np.max(debiased_surrogates, axis = 0)
            if USE_NORMAL_DIST[run_index]:
                mean = np.mean(samples_from_max_dist)
                std = np.std(samples_from_max_dist)
                p_val = 1 - norm.cdf(debiased_TE[index_of_max_candidate], loc = mean, scale = std)
                if candidates[index_of_max_candidate] not in [cut[2] for cut in cutoffs_full if cut[1] == target]:
                    cutoffs_full.append((p_val, target, candidates[index_of_max_candidate],
                                         (debiased_TE[index_of_max_candidate] - mean)/std, sorted_surrogates[source_index, :]))
            else:
                index_of_first_greater_than_estimate = np.searchsorted(samples_from_max_dist > debiased_TE[index_of_max_candidate], 1)
                p_val = 1 - (index_of_first_greater_than_estimate / NUM_SURROGATES_PER_TE_VAL)
                if candidates[index_of_max_candidate] not in [cut[2] for cut in cutoffs_full if cut[1] == target]:
                    cutoffs_full.append((p_val, target, candidates[index_of_max_candidate]))

fprs_glm = [0]
tprs_glm = [0]
for lamb in [1e-2, 5e-3, 2e-3, 1e-3, 5e-4]:
    candidates = np.arange(0, 50, dtype = np.intc)
    candidates = np.delete(candidates, target)
    #print("target", target)
    file_name = RESULTS_FILES_PREFIX_GLM[run_index] + str(NUM_TARGET_SPIKES) + "_" + str(lamb) + "_" + str(REP) + ".pk"
    cand_file = Path(file_name)
    inferred_connectivity_whole = np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = np.intc)
    if not cand_file.is_file():
        print("file not found:", file_name)
        inferred_connectivity_whole[:, :] = np.ma.masked
    else:
        inferred_connectivity_whole = pickle.load(open(file_name, 'rb'))
        confusion_matrix = sklearn.metrics.confusion_matrix(connectivity_matrix.flatten(), inferred_connectivity_whole.flatten())
        print(confusion_matrix)
        FP = confusion_matrix[0, 1]
        FN = confusion_matrix[1, 0]
        TP = confusion_matrix[1, 1]
        TN = confusion_matrix[0, 0]
        print(TN)
        TPR = TP/(TP+FN)
        FPR = FP/(FP+TN)

        fprs_glm.append(FPR)
        tprs_glm.append(TPR)

print(fprs_glm)
print(tprs_glm)

if USE_NORMAL_DIST[run_index]:
    cutoffs_full.sort(key = lambda tup : (tup[0], tup[3]))
    cutoffs_func.sort(key = lambda tup : (tup[0], tup[3]))
    #cutoffs_full.sort(key = lambda tup : tup[0])
else:
    cutoffs_full.sort(key = lambda tup : tup[0])
    cutoffs_func.sort(key = lambda tup : tup[0])
#cutoffs_full = cutoffs_full[:]
print(len(cutoffs_func), num_positives + num_negatives)

#for cut in cutoffs_full:
    #print(cut[4][:5])
 #   sns.histplot(cut[4], kde = True)
  #  plt.show()

tprs_full = [0]
fprs_full = [0]
num_false_positives = 0
num_true_positives = 0
for i in range(len(cutoffs_full)):
    if connectivity_matrix[cutoffs_full[i][2], cutoffs_full[i][1]]:
        num_true_positives += 1
    else:
        num_false_positives += 1

    if USE_NORMAL_DIST:
        tprs_full.append(num_true_positives / num_positives)
        fprs_full.append(num_false_positives / num_negatives)
    elif i < len(cutoffs_full) - 1 and cutoffs_full[i + 1][0] != cutoffs_full[i][0]:
        tprs_full.append(num_true_positives / num_positives)
        fprs_full.append(num_false_positives / num_negatives)



tprs_func = [0]
fprs_func = [0]
num_false_positives = 0
num_true_positives = 0
for i in range(len(cutoffs_func)):
    if connectivity_matrix[cutoffs_func[i][2], cutoffs_func[i][1]]:
        num_true_positives += 1
    else:
        num_false_positives += 1

    if USE_NORMAL_DIST:
        tprs_func.append(num_true_positives / num_positives)
        fprs_func.append(num_false_positives / num_negatives)
    elif i < len(cutoffs) - 1 and cutoffs[i + 1][0] != cutoffs[i][0]:
        tprs_func.append(num_true_positives / num_positives)
        fprs_func.append(num_false_positives / num_negatives)

print(num_true_positives, num_positives)
print(num_false_positives, num_negatives)

font = {'family' : 'normal',
        'size'   : 12}
plt.rc('font', **font)
plt.subplots_adjust(bottom=0.15)

plt.step(fprs_full, tprs_full, where = 'post')
plt.step(fprs_glm, tprs_glm, where = 'post')
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
#plt.title("ROC for full algorithm (minus pruning)")
x = np.arange(0.0, 0.04, step = 0.001)
y = np.arange(0.0, 0.04, step = 0.001)
plt.plot(x, y, linestyle = 'dashed', c = 'black')
plt.ylim([0, 1.1])
plt.savefig(SAVE_PREFIX[run_index][0] + str(NUM_TARGET_SPIKES) + ".png")
plt.show()            



plt.plot(fprs_full, tprs_full, label = "full algorithm")
plt.plot(fprs_func, tprs_func, label = "pairwise")
plt.legend()
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
#plt.title("ROC for functional network")
x = np.arange(0.0, 1.01, step = 0.01)
y = np.arange(0.0, 1.01, step = 0.01)
plt.plot(x, y, linestyle = 'dashed', c = 'black')             
plt.savefig(SAVE_PREFIX[run_index][1] + str(NUM_TARGET_SPIKES) + ".png")
plt.show()            
