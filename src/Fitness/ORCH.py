import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import seaborn as sns
import os

def Calculate_Relative_Error_Coef_1_0(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    
    Err_ORCH = np.abs(data_d[species]-data_r[species])/np.maximum(np.abs(data_d[species]),eps)
    mask = np.abs(data_d[species])<eps
    Err_ORCH[mask] = 0
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 0.00)
        
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)
    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err
    
def Calculate_Relative_Error_Coef_1_0_LOG(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    data_d_species = data_d[species]
    data_r_species = data_r[species]
    
    data_d_species[data_d_species<eps]=eps
    data_r_species[data_r_species<eps]=eps
    data_d_log = data_d_species.apply(np.log)  
    data_r_log = data_r_species.apply(np.log)
    Err_ORCH = np.abs(data_d_log[species]-data_r_log[species])/np.abs(data_d_log[species])
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 0.00)
        
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)
    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err

def Calculate_ORCH(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    
    Err_ORCH = np.abs(data_d[species]-data_r[species])/np.maximum(np.abs(data_d[species]),eps)
    mask = np.abs(data_d[species])<eps
    Err_ORCH[mask] = 0
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 0.05)
        
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)
    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err
    
def Calculate_ORCH_COEF1(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    
    Err_ORCH = np.abs(data_d[species]-data_r[species])/np.maximum(np.abs(data_d[species]),eps)
    mask = np.abs(data_d[species])<eps
    Err_ORCH[mask] = 0
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 1)
        
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)
    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err
    
 
def Calculate_ORCH_LOG(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    data_d_species = data_d[species]
    data_r_species = data_r[species]
    
    data_d_species[data_d_species<eps]=eps
    data_r_species[data_r_species<eps]=eps
    data_d_log = data_d_species.apply(np.log)  
    data_r_log = data_r_species.apply(np.log)
    Err_ORCH = np.abs(data_d_log[species]-data_r_log[species])/np.abs(data_d_log[species])
    
    
    # mask = np.abs(data_d[species])<eps
    # Err_ORCH[mask] = 0
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 0.05)
    
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)
    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err
    
    

def Calculate_ORCH_LOG_COEF1(data_d,data_r,input,flag_output): 
    eps = 1e-12
    species = [col for col in data_r.columns if col.startswith("Y_")]
    data_d_species = data_d[species]
    data_r_species = data_r[species]
    
    data_d_species[data_d_species<eps]=eps
    data_r_species[data_r_species<eps]=eps
    
    data_d_log = data_d_species.apply(np.log)  
    data_r_log = data_r_species.apply(np.log)
    Err_ORCH = np.abs(data_d_log[species]-data_r_log[species])/np.abs(data_d_log[species])
    
    
    # mask = np.abs(data_d[species])<eps
    # Err_ORCH[mask] = 0
    
    Err_ORCH["P_Init"]  = data_d["P_Init"]
    Err_ORCH["T_Init"]  = data_d["T_Init"]
    Err_ORCH["Phi_Init"]  =   data_d["Phi_Init"]
    Err_ORCH["Mixt_Init"] = data_d["Mixt_Init"]
    
    value_fitness_species =[]
    for s in species:
        k = input.get(s, 1)
        
        value_fitness_species.append(k*np.sum(Err_ORCH[s]))
    
    Err = np.sum(value_fitness_species)

    
    if flag_output == True : 
        return Err,Err_ORCH,value_fitness_species
    else : 
        return Err
    
    