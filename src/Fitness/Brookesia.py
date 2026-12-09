# https://hal.science/hal-03271310/document

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import seaborn as sns
import os


def Calculate_Brookesia_MEAN(data_d,data_r,sp_input,flag_output) : 
    
    case = data_d["P_Init"].nunique()*  data_d["T_Init"].nunique()  *  data_d["Phi_Init"].nunique()  *  data_d["Mixt_Init"].nunique() 
    lenght= int(data_d.shape[0]/ case)
    
    if isinstance(sp_input, list) and sp_input:
        species = sp_input
    else:
        species = [col for col in data_r.columns if col.startswith("Y_")]
    
    Err_IDT =[] 
    Err_T = []
    Err_s = []
    Err= []
    for c in range(case): 
        loc_data_d = data_d.iloc[c*lenght:c*lenght+lenght]
        loc_data_r = data_r.iloc[c*lenght:c*lenght+lenght]
        

        Err_loc_s =[]
        for s in species : 
            top_s = np.abs(np.trapezoid(loc_data_d[s],loc_data_d["common_grid"]) - np.trapezoid(loc_data_r[s],loc_data_r["common_grid"]))
            
            bot_s = np.trapezoid(loc_data_d[s],loc_data_d["common_grid"])
            Err_loc_s.append(top_s/bot_s)
            Err.append(top_s/bot_s)
        Err_s.append(Err_loc_s)
        
        top_t = np.abs(np.trapezoid(loc_data_d["T"],loc_data_d["common_grid"]) - np.trapezoid(loc_data_r["T"],loc_data_r["common_grid"]))
        bot_t = np.trapezoid(loc_data_d["T"],loc_data_d["common_grid"])
        Err_T.append(top_t/bot_t)
        Err.append(top_t/bot_t)
        
         
        Err_IDT.append(np.abs(1 - (loc_data_r["IDT"].iloc[0]/loc_data_d["IDT"].iloc[0])))
        Err.append(np.abs(1 - (loc_data_r["IDT"].iloc[0]/loc_data_d["IDT"].iloc[0])))
        
      
        
       
    if flag_output == True : 
        return Err_s, Err_T, Err_IDT ,Err,1/np.mean(Err)
    
            
    return 1/np.mean(Err)


def Calculate_Brookesia_MAX(data_d,data_r,sp_input,flag_output) : 
    
    case = data_d["P_Init"].nunique()*  data_d["T_Init"].nunique()  *  data_d["Phi_Init"].nunique()  *  data_d["Mixt_Init"].nunique() 
    lenght= int(data_d.shape[0]/ case)
    
    if isinstance(sp_input, list) and sp_input:
        species = sp_input
    else:
        species = [col for col in data_r.columns if col.startswith("Y_")]
    
    Err_IDT =[] 
    Err_T = []
    Err_s = []
    Err= []
    for c in range(case): 
        loc_data_d = data_d.iloc[c*lenght:c*lenght+lenght]
        loc_data_r = data_r.iloc[c*lenght:c*lenght+lenght]
        
        Err_loc_s =[]
        for s in species : 
            top_s = np.abs(np.trapezoid(loc_data_d[s],loc_data_d["common_grid"]) - np.trapezoid(loc_data_r[s],loc_data_r["common_grid"]))
            
            bot_s = np.trapezoid(loc_data_d[s],loc_data_d["common_grid"])
            Err_loc_s.append(top_s/bot_s)
            Err.append(top_s/bot_s)
        Err_s.append(Err_loc_s)             
        
        top_t = np.abs(np.trapezoid(loc_data_d["T"],loc_data_d["common_grid"]) - np.trapezoid(loc_data_r["T"],loc_data_r["common_grid"]))
        bot_t = np.trapezoid(loc_data_d["T"],loc_data_d["common_grid"])
        Err_T.append(top_t/bot_t)
        Err.append(top_t/bot_t)
        
        Err_IDT.append(np.abs(1 - (loc_data_r["IDT"].iloc[0]/loc_data_d["IDT"].iloc[0])))
        Err.append(np.abs(1 - (loc_data_r["IDT"].iloc[0]/loc_data_d["IDT"].iloc[0])))
        
        
       
             
    if flag_output == True : 
        return Err_s, Err_T, Err_IDT

    return 1/np.max(Err)
    
    
    
    