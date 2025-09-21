import pickle
import sys
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.cm as cm


NUM_TARGETS = 50
EXCITATORY_TO_INHIBITORY_CUTOFF = 29
SPIKE_LENGTHS = [
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000, 5000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    [100, 300, 500, 1000, 3000],
    ]
NUM_REPS = [
    [10, 10, 10, 10, 5],
    [10, 10, 10, 10, 5],
    [10, 10, 10, 10, 5, 3],
    [10, 10, 10, 10, 5],
    [10, 10, 10, 10, 5],
    [10, 10, 10, 5, 5],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    [10, 10, 10, 10, 10],
    ]
#SPIKE_LENGTHS = [1000, 3000]
#SPIKE_LENGTHS = [500, 1000, 3000, 5000]
#SPIKE_LENGTHS = [500, 1000]
#SPIKE_LENGTHS = [500]

CONNECTIONS_FILE_PREFIXES = [
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_regStim",
                             "connections_LIF_semiRegStim",
                             "connections_LIF_poissStim",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                             "connections_LIF_morecorrelated2",
                             "connections_LIF_lesscorrelated2",
                             "connections_LIF_medcorrelated2",
                            ]
RESULTS_FILE_NAME_PREFIXS = ["results/inferred_sources_target_lesscorrelated2_",
                             "results/inferred_sources_target_medcorrelated2_",
                             "results/inferred_sources_target_morecorrelated2_",
                             "results/inferred_sources_target_regStim_",
                             "results/inferred_sources_target_semiRegStim_",
                             "results/inferred_sources_target_poissStim_",
                             "shinomoto_downloaded/lesscorrelated2_",
                             "shinomoto_downloaded/medcorrelated2_",
                             "shinomoto_downloaded/morecorrelated2_",
                             "results/inferred_sources_target_GLM2_lesscorrelated2_",
                             "results/inferred_sources_target_GLM2_medcorrelated2_",
                             "results/inferred_sources_target_GLM2_morecorrelated2_",
                             "results/inferred_sources_target_GLM4_lesscorrelated2_",
                             "results/inferred_sources_target_GLM4_medcorrelated2_",
                             "results/inferred_sources_target_GLM4_morecorrelated2_",
                             "results/inferred_sources_target_GLM5_low_dt_lesscorrelated2_",
                             "results/inferred_sources_target_GLM5_low_dt_medcorrelated2_",
                             "results/inferred_sources_target_GLM5_low_dt_morecorrelated2_",
                             "results/inferred_sources_target_GLM14_knots_lesscorrelated2_",
                             "results/inferred_sources_target_GLM14_knots_medcorrelated2_",
                             "results/inferred_sources_target_GLM14_knots_morecorrelated2_",
                             "results/inferred_sources_target_GLM_smalldt_4_lesscorrelated2_",
                             "results/inferred_sources_target_GLM_smalldt_4_medcorrelated2_",
                            ]
PLOT_FILE_NAME_PREFIXS = ["plots2/lesssync_",
                          "plots2/medsync_",
                          "plots2/sync_",
                          "plots2/regStim_",
                          "plots2/semiRegStim_",
                          "plots2/poissStim_",
                          "plots2/shinomoto_lesssync_",
                          "plots2/shinomoto_medsync_",
                          "plots2/shinomoto_sync_",
                          "plots2/GLM_lessync_",
                          "plots2/GLM_medsync_",
                          "plots2/GLM_sync_",
                          "plots2/large_dt_GLM_lessync_",
                          "plots2/large_dt_GLM_medsync_",
                          "plots2/large_dt_GLM_sync_",
                          "plots2/low_dt_GLM_lessync_",
                          "plots2/low_dt_GLM_medsync_",
                          "plots2/low_dt_GLM_sync_",
                          "plots2/knots_lessync_",
                          "plots2/knots_medsync_",
                          "plots2/knots_sync_",
                          "plots2/smalldt_GLM_lessync_",
                          "plots2/smalldt_GLM_medsync_",
                          ]
RUN_TYPE_LABELS = ["Lower synchrony network",
                   "Medium synchrony network",
                   "High synchrony network",
                   "Regular stimulus",
                   "Semi Regular stimulus",
                   "Poisson stimulus",
                   "Lower synchrony network",
                   "Medium synchrony network",
                   "High synchrony network",
                   "GLM lower synchrony network",
                   "GLM medium synchrony network",
                   "GLM high synchrony network",
                   "Large dt GLM lower synchrony network",
                   "Large dt GLM medium synchrony network",
                   "Large dt GLM high synchrony network",
                   "Low dt GLM lower synchrony network",
                   "Low dt GLM medium synchrony network",
                   "Low dt GLM high synchrony network",
                   "Reduced number of spline knots lower synchrony network",
                   "Reduced number of spline knots medium synchrony network",
                   "Reduced number of spline knots high synchrony network",
                   "Small dt GLM lower synchrony network",
                   "Small dt GLM med synchrony network",
                   ]
EI_SPECIFICATION_STRINGS = ["overall", "excitatory", "inhibitory"]


type_index = int(sys.argv[1])
results_file_name_prefix = RESULTS_FILE_NAME_PREFIXS[type_index]
print(results_file_name_prefix)

plot_file_name_prefix = PLOT_FILE_NAME_PREFIXS[type_index]
run_type_label = RUN_TYPE_LABELS[type_index]

# Ordering is: overall, excitatory, inhibitory
precisions = [np.zeros((NUM_REPS[type_index][i], 3)) for i in range(len(NUM_REPS[type_index]))]
recalls = [np.zeros((NUM_REPS[type_index][i], 3)) for i in range(len(NUM_REPS[type_index]))]

def cons_to_matrix(cons, num_targets):
    connectivity_matrix = np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = np.bool)
    for con in cons:
        connectivity_matrix[con[0], con[1]] = 1
    return connectivity_matrix

for num_spikes_index in range(len(SPIKE_LENGTHS[type_index])):
    for rep in range(NUM_REPS[type_index][num_spikes_index]):

        cons = pickle.load(open(CONNECTIONS_FILE_PREFIXES[type_index] + "_" + str(rep + 1) + ".pk", 'rb'))
        connectivity_matrix_whole = cons_to_matrix(cons, NUM_TARGETS)
        inferred_connectivity_whole = np.ma.array(np.zeros((NUM_TARGETS, NUM_TARGETS), dtype = np.bool))

        if  type_index < 6:
            for i in range(NUM_TARGETS):
                file_name = results_file_name_prefix + str(SPIKE_LENGTHS[type_index][num_spikes_index]) + "_" + str(rep + 1) + "_" + str(i) +".pk"
                cand_file = Path(file_name)
                if cand_file.is_file():
                    res = pickle.load(open(file_name, 'rb'))
                    for source in res.keys():
                        inferred_connectivity_whole[source, i] = True
                else:
                    inferred_connectivity_whole[:, i] = np.ma.masked
                    print("missing ", file_name)
        elif  type_index < 9:
            file_name = results_file_name_prefix + str(SPIKE_LENGTHS[type_index][num_spikes_index]) + "_" + str(rep + 1) +".csv"
            cand_file = Path(file_name)
            if cand_file.is_file():
                with open(file_name, 'r', encoding='utf-8-sig') as f: 
                    #oh_all = np.genfromtxt(f, dtype=float, delimiter=',')
                    inferred_connectivity_whole = np.genfromtxt(f, delimiter = ',')
                    inferred_connectivity_whole = np.transpose(inferred_connectivity_whole)
                
            else:
                print("missing ", file_name)
        else:
            file_name = results_file_name_prefix + str(SPIKE_LENGTHS[type_index][num_spikes_index]) + "_" + str(rep + 1) + ".pk"
            cand_file = Path(file_name)
            if cand_file.is_file():
                inferred_connectivity_whole = pickle.load(open(file_name, 'rb'))
            else:
                inferred_connectivity_whole[:, :] = np.ma.masked
                print("missing ", file_name)
            
            #print(inferred_connectivity_whole[:5, :5])
            #inferred_connectivity_whole = np.abs(inferred_connectivity_whole) > 0.2

        connectivity_matrix_exc = connectivity_matrix_whole[:EXCITATORY_TO_INHIBITORY_CUTOFF, :]
        inferred_connectivity_exc = inferred_connectivity_whole[:EXCITATORY_TO_INHIBITORY_CUTOFF, :]
        connectivity_matrix_inh = connectivity_matrix_whole[EXCITATORY_TO_INHIBITORY_CUTOFF:, :]
        inferred_connectivity_inh = inferred_connectivity_whole[EXCITATORY_TO_INHIBITORY_CUTOFF:, :]

        connectivity_matrix = [connectivity_matrix_whole, connectivity_matrix_exc, connectivity_matrix_inh]
        inferred_connectivity = [inferred_connectivity_whole, inferred_connectivity_exc, inferred_connectivity_inh]

        for k in range(3):
            true_positives = np.sum(np.logical_and(inferred_connectivity[k], connectivity_matrix[k]))
            false_positives = np.sum(np.logical_and(inferred_connectivity[k], np.logical_not(connectivity_matrix[k])))
            false_negatives = np.sum(np.logical_and(np.logical_not(inferred_connectivity[k]), connectivity_matrix[k]))
            precisions[num_spikes_index][rep, k] = true_positives/(true_positives + false_positives)
            recalls[num_spikes_index][rep, k] = true_positives/(true_positives + false_negatives)

print("precision 500: ", precisions[0][0, 0])
#print("precision 1000: ", precisions[0][1, 0])
print(np.repeat(SPIKE_LENGTHS[type_index], NUM_REPS[type_index]))

plt.clf()
font = {'family' : 'normal',
        'size'   : 12}
plt.rc('font', **font)
plt.subplots_adjust(bottom=0.15)


for i in range(3):
    num_spikes = np.repeat(SPIKE_LENGTHS[type_index][0], NUM_REPS[type_index][0])
    vals = precisions[0][:, i]
    for j in range(1, len(SPIKE_LENGTHS[type_index])):
        num_spikes = np.concatenate((num_spikes, np.repeat(SPIKE_LENGTHS[type_index][j], NUM_REPS[type_index][j])))
        vals = np.concatenate((vals, precisions[j][:, i]))
    print()
    for k in range(5):
        print(vals[(10*k):(10*(k+1))])
    print()
    plt.scatter(num_spikes, vals, marker = 'o', label = EI_SPECIFICATION_STRINGS[i],
                alpha = 0.6)
    mean_precisions = [np.mean(precisions[j][:, i]) for j in range(len(precisions))]
    print(mean_precisions)
    plt.plot(SPIKE_LENGTHS[type_index], mean_precisions)
    plt.xscale('log')
    plt.xticks(ticks = SPIKE_LENGTHS[type_index], labels = [str(length) for length in SPIKE_LENGTHS[type_index]])
plt.legend()
plt.xlabel("number of target spikes")
plt.ylabel("precision")
#plt.ylim([0.5, 1.05])
plt.ylim([0.0, 1.05])
#plt.title(run_type_label + ": precision")
plt.savefig(plot_file_name_prefix + "precision")
plt.show()

plt.clf()
for i in range(3):
    num_spikes = np.repeat(SPIKE_LENGTHS[type_index][0], NUM_REPS[type_index][0])
    vals = recalls[0][:, i]
    for j in range(1, len(SPIKE_LENGTHS[type_index])):
        num_spikes = np.concatenate((num_spikes, np.repeat(SPIKE_LENGTHS[type_index][j], NUM_REPS[type_index][j])))
        vals = np.concatenate((vals, recalls[j][:, i]))
    print()
    for k in range(5):
        print(vals[(10*k):(10*(k+1))])
    print()
    plt.scatter(num_spikes, vals, marker = 'o', label = EI_SPECIFICATION_STRINGS[i],
                alpha = 0.6)
    mean_recalls = [np.mean(recalls[j][:, i]) for j in range(len(recalls))]
    plt.plot(SPIKE_LENGTHS[type_index], mean_recalls)
    plt.xscale('log')
    plt.xticks(ticks = SPIKE_LENGTHS[type_index], labels = [str(length) for length in SPIKE_LENGTHS[type_index]])
plt.legend()
plt.xlabel("number of target spikes")
plt.ylabel("recall")
plt.ylim([0, 1.05])
#plt.title(run_type_label + ": recall")
plt.savefig(plot_file_name_prefix + "recall")
plt.show()
