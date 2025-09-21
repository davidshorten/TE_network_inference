from brian2 import *
import numpy as np
import pickle
#prefs.codegen.target = 'cython'

set_device('cpp_standalone', directory = "brain_output", debug=False)

#start_scope()
defaultclock.dt = 0.1 * ms

N = 50
tau = 20 * ms
V_reset = 0 * mV
V_threshold = 40 * mV
ei_ratio = 2
eqs = '''
dv/dt = - (v/tau) + (g_exc_tot/ms) - ((ei_ratio * g_inh_tot)/ms) + (g_poiss_tot/ms) - (g_poiss_inh_tot/ms) : volt
g_exc_tot : volt
g_inh_tot : volt
g_poiss_tot : volt
g_poiss_inh_tot : volt
'''
G = NeuronGroup(N, eqs, threshold = 'v > V_threshold', reset='v = V_reset', refractory = 2 * ms)
G.v = 0

excitatory_sources = []
excitatory_targets = []
inhibitory_sources = []
inhibitory_targets = []

for i in range(N):
    added_for_this_i = []
    while len(added_for_this_i) < 3:
        new_ind = np.random.randint(0, 0.6*N)
        if not ((new_ind in added_for_this_i) or (new_ind == i)):
            added_for_this_i.append(new_ind)
            excitatory_sources.append(new_ind)
            excitatory_targets.append(i)
                
for i in range(N):
    added_for_this_i = []
    while len(added_for_this_i) < 2:
        new_ind = np.random.randint(int(round(0.6 * N)), N)
        if not ((new_ind in added_for_this_i) or (new_ind == i)):
            added_for_this_i.append(new_ind)
            inhibitory_sources.append(new_ind)
            inhibitory_targets.append(i)

tau_syn = 1.0 * ms
syn_eq_exc ='''
dg/dt = -g / tau_syn: volt
g_exc_tot_post = g : volt (summed)
'''
syn_eq_inh ='''
dg/dt = -g / tau_syn: volt
g_inh_tot_post = g : volt (summed)
'''

syn_eq_poiss ='''
dg/dt = -g / tau_syn: volt
g_poiss_tot_post = g : volt (summed)
'''
syn_eq_poiss_inh ='''
dg/dt = -g / tau_syn: volt
g_poiss_inh_tot_post = g : volt (summed)
'''
w = 17.5 * mV
S_exc = Synapses(G, G, model = syn_eq_exc, pre = 'g += w')
S_exc.connect(i = excitatory_sources, j = excitatory_targets)
S_exc.delay = '(1) * ms'
S_inh = Synapses(G, G, model = syn_eq_inh, pre = 'g += w')
S_inh.connect(i = inhibitory_sources, j = inhibitory_targets)
S_inh.delay = '(1) * ms'



upper_time = 300
#upper_time = 20
jitter = 0.5e-3
times = []
indices = []
for i in range(N):
    rate = 500 + np.random.normal(loc = 0, scale = 25)
    #intervals = 1/rate * np.ones(int(rate * upper_time))
    intervals = np.random.exponential(scale = 1/rate, size = (int(rate * upper_time),))
    #intervals = intervals + np.random.normal(size = (len(intervals),), scale = jitter)
    intervals = np.clip(intervals, 0.1e-3, 1)
    gen_times = np.cumsum(intervals)
    gen_times = gen_times * second
    if i == 0:
        print(gen_times[:20])
    times.extend(gen_times)
    indices.extend(i * np.ones(len(gen_times), dtype = np.intc))
    #if i == 0:
     #   print(times)
      #  print(indices)

w_Poiss = 4 * mV
P = SpikeGeneratorGroup(N, indices, times)
S_Poiss = Synapses(P, G, model = syn_eq_poiss, pre = 'g += w_Poiss')
S_Poiss.connect('i == j')
#P_inh = PoissonGroup(N, 1 * np.ones(N) * Hz)
#S_Poiss_inh = Synapses(P_inh, G, model = syn_eq_poiss_inh, pre = 'g += w_Poiss')
#S_Poiss_inh.connect('i == j')


M_spikes = SpikeMonitor(G)

run(upper_time*second, report = 'stdout')

#plot(M_spikes.t/ms, M_spikes.i, '.k', ms = 3)
#plt.show()

trains = []

indices = np.array(M_spikes.i)
for j in range(N):
    trains.append(np.zeros(sum(indices == j)))
#times = np.array(M_spikes.t, dtype = np.float32)
for j in range(N):
    trains[j] = np.array(M_spikes.t[np.argwhere(M_spikes.i == j)]).squeeze()
    print(len(trains[j]))
    
spikes_file = open("spikes_LIF_poissStim" + "_" + sys.argv[1] + ".pk", "wb")    
pickle.dump(trains, spikes_file)
cons = []
for i in range(len(excitatory_sources)):
    cons.append([excitatory_sources[i], excitatory_targets[i]])
for i in range(len(inhibitory_sources)):
    cons.append([inhibitory_sources[i], inhibitory_targets[i]])
connections_file = open("connections_LIF_poissStim" + "_" + sys.argv[1] + ".pk", "wb")    
pickle.dump(cons, connections_file)
spikes_file.close()
connections_file.close()

# for i in range(len(cons)):
#     print(cons[i])

# spikes_file = open("spikes_shinomoto.txt", "w")
# for i in range(len(trains)):
#     first_spike = True
#     #spikes_file.write("{ ")
#     for spike in trains[i]:
#         if first_spike:
#             first_spike = False
#         else:
#             spikes_file.write(", ")
#         spikes_file.write(str(1e3 * float(spike)))
#     spikes_file.write(";\n")
