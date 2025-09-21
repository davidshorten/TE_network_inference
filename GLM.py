import multiprocessing as mp
import sys
from functools import partial
import pickle
import numpy as np
import statsmodels.api as sm
from sklearn import metrics
import copy
import scipy.interpolate as interp
#import matplotlib.pyplot as plt


NUM_THREADS = 13
NUM_TARGETS = 50

DT = 0.002
# Modified locations
#KNOT_LOCATIONS = [0, 10, 25, 50, 100]
# Original proposed in paper
KNOT_LOCATIONS = [0, 2, 5, 7, 10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
# All our other experiments
#KNOT_LOCATIONS = [0, 2, 5, 7, 10, 25, 50]
SPLINE_DEGREE = 3
ALPHA_VALS = [1e-2, 5e-3, 2e-3, 1e-3, 5e-4]

net_type_name = sys.argv[1]
num_spikes_string = sys.argv[2]
num_spikes = int(num_spikes_string)

OUTPUT_FILE_PREFIX = "results/inferred_sources_target_GLM10_knots_" + net_type_name + "_" + num_spikes_string
SPIKES_FILE_PREFIX = "spikes_LIF_" + net_type_name
CONNECTIONS_FILE_PREFIX = "connections_LIF_" + net_type_name

def cons_to_matrix(cons, num_targets):
    connectivity_matrix = np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = np.bool)
    for con in cons:
        connectivity_matrix[con[0], con[1]] = 1
    return connectivity_matrix



def get_sources_for_target(target_index, binned_trains, X, num_bins, filter_length, embed_length):

    print("target", target_index)

    glm_poissonexp = sm.GLM(endog = binned_trains[target_index][filter_length:], exog = X, family=sm.families.Poisson())
    results_at_alphas = []

    for alpha in ALPHA_VALS:
        res = glm_poissonexp.fit_regularized(alpha = alpha, L1_wt = 1.0, maxiter = 20, cnvrg_tol = 1e-4, refit = True)
        #res = glm_poissonexp.fit_regularized(alpha = 1e-3, L1_wt = 1.0, maxiter = 40, cnvrg_tol = 1e-6, refit = False)

        num_nonzero = 0
        sources = []
        for i in range(NUM_TARGETS):
            is_con = False
            for j in range(embed_length):
                if np.abs(res.params[i * embed_length + j]) > 0:
                    is_con = True
                    num_nonzero += 1
            if i != target_index and is_con:
                sources.append(i)

        aic = -2 * res.llf + num_nonzero * np.log(num_bins - filter_length)
        #print("alpha", alpha, "AIC:", aic)
        results_at_alphas.append([aic, sources])

    index_of_min = np.argmin([results_at_alphas[i][0] for i in range(len(results_at_alphas))])
    print(index_of_min)
    #return target_index, results_at_alphas[index_of_min][1]
    return target_index, sources


        
def fit_for_params(dt, num_spikes, spikes):

    con_mat_pred = np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = bool)
    upper_time_bound = np.mean([spikes[i][num_spikes] for i in range(len(spikes))])
    binned_trains = []
    num_bins = int(round(upper_time_bound / dt))
    time_bins = np.arange(num_bins + 1) * dt
    spikes2 = copy.deepcopy(spikes)

    for i in range(len(spikes)):
        spikes2[i] = spikes[i][spikes[i][:] < upper_time_bound]
        binned_train, _ = np.histogram(spikes2[i][:], time_bins)
        binned_trains.append(binned_train)

    filters = []
    knots_n = len(KNOT_LOCATIONS) + SPLINE_DEGREE - 1
    knots = np.zeros(knots_n + SPLINE_DEGREE + 1)
    for i in range(knots_n - SPLINE_DEGREE + 1):
        knots[i + SPLINE_DEGREE] = KNOT_LOCATIONS[i]
    for i in range(SPLINE_DEGREE):
        knots[i] = 0
        knots[-1-i] = KNOT_LOCATIONS[-1]

    embed_length = knots_n
    
    for i in range(embed_length):
        weights = np.zeros(knots_n + SPLINE_DEGREE + 1)
        weights[i] = 1
        spl = interp.BSpline(knots, weights, 3, extrapolate = False)
        filt_vals = []
        for t in range(int(round(knots[knots_n + SPLINE_DEGREE - 3]))):
            filt_vals.append(float(spl(t)))
        filt_vals = np.array(filt_vals)
        filters.append(filt_vals)

    embed_length = knots_n
    filter_length = int(round(knots[embed_length]))
    X = np.zeros((num_bins - filter_length, embed_length * NUM_TARGETS + 1))
    for i in range(num_bins - filter_length):
        for j in range(NUM_TARGETS):            
            for k in range(embed_length):
                X[i, (j * embed_length) + k] = np.dot(binned_trains[j][i:(i + filter_length)], filters[k])
    X[:, -1] = np.ones(num_bins - filter_length)
    
    pool = mp.Pool(NUM_THREADS)
    indices, sources = zip(*pool.map(partial(get_sources_for_target, binned_trains = binned_trains, X = X,
                                             num_bins = num_bins, filter_length = filter_length, embed_length = embed_length), range(NUM_TARGETS)))

    for i in range(len(indices)):
        for source in sources[i]:
            con_mat_pred[source, indices[i]] = True

    return con_mat_pred

for i in range(1, 11):
    print("rep", i)

    spikes = pickle.load(open(SPIKES_FILE_PREFIX + "_" + str(i) + ".pk", 'rb'))

    cons = pickle.load(open(CONNECTIONS_FILE_PREFIX  + "_" +  str(i) + ".pk", 'rb'))
    con_mat = cons_to_matrix(cons, NUM_TARGETS)

    con_mat_pred = fit_for_params(DT, num_spikes, spikes)
    print()
    print(np.sum(con_mat_pred.flatten()), np.sum(con_mat.flatten()))
    print(con_mat_pred.flatten(), con_mat.flatten())
    print()
    #print("num spikes:", num_spikes, "Num filter bins", knots_n)
    #print("akaike", akaike)
    print("balanced acc", metrics.balanced_accuracy_score(con_mat.flatten(), con_mat_pred.flatten()))
    print("acc", metrics.accuracy_score(con_mat.flatten(), con_mat_pred.flatten()))
    print("precision", metrics.precision_score(con_mat.flatten(), con_mat_pred.flatten()))
    print("recall", metrics.recall_score(con_mat.flatten(), con_mat_pred.flatten()))

    pickle.dump(con_mat_pred, open(OUTPUT_FILE_PREFIX + "_" + str(i) + ".pk", 'wb'))

#glm_poissonexp.fit(X, binned_trains[TARGET][(knots_n):])

#constant_beta = glm_poissonexp[-1].fit_['beta0']
#filter_beta = glm_poissonexp[-1].fit_['beta']

#print(glm_poissonexp.beta0_)
#for i in range(NUM_TARGETS):
#    print(glm_poissonexp.beta_[(i * knots_n):((i + 1) * knots_n)], con_mat[i, TARGET])
