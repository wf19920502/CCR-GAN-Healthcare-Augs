from cycleModel import *
from EMRRGAN import  *
import torch
import GAN
import WGAN
# from dadaptation import dadapt_adam


#stroke
filename ="../data/Data_preprocess/Stroke/stroke_train.npy"
testname ="../data/Data_preprocess/Stroke/stroke_test.npy"
GinputDim = 21
Glayer= [16,16,16]
DinputDim= 21
compressDim = 16
Dlayer=[8,8]
argparam={"lr":1e-4,"weight_decay":0.001,"eps":1e-07}
AEpath="../model/stroke/CycleAE.pth"
classifierpath = "../model/stroke/classifier.pth"
dataSavePath = "../data/SynData/onehot_Binary_stroke/"
modelpath="../model/stroke/"
Label = -1
D_size = 18
C_size = 3
latent_size=16
active = 'gumbel' #active= False;active= gumbel;active= onehot;
# active = False
# active = 'onehot'
Cols = [['D', 2], ['D', 2], ['D', 2], ['D', 2], ['D', 4], ['D', 2], ['D', 4], ['C', 3]]


emrlayer = compressDim

__all__=["STS"]

STS = {
    "dataSavePath":dataSavePath,
    "filename":filename,
    "AEpath":AEpath,
#     "EMRAEpath":EMRAEpath,
    "epoch":2000,
    "createsize":3000,
    "Label":Label,
    "modelpath":modelpath,
    "Cpath":classifierpath,
    "D_size":D_size,
    "active":active,
    "Cols":Cols,
    "models":{
        "AE":{
            "filename":filename,
            "testname": testname,
            "lr":1e-3,
            "epochs":300,
            "Elayer":[compressDim],
            "Dlayer":[DinputDim]
        },
        "ClassifierModel":{
            "filename": filename,
            "testname": testname,
            "lr": 1e-3,
            "epochs": 1200,
            "alph":0.957,    #stroke
            "gamm":2,
            "inputDim": DinputDim,
            "layer": [DinputDim,DinputDim,DinputDim,1],
            "Optionfunc": torch.optim.Adam,
#             "Optionfunc": dadapt_adam.DAdaptAdam,
            "argparam": argparam,
            "classifierpath":classifierpath
        },
        "DualVAE":{
            "filename": filename,
            "testname": testname,
            "lr": 1e-3,
            "epochs": 1200,
            "modelarg":{
                "D_infeature":D_size,
                "C_infeature":DinputDim - D_size,
                "latent_size":latent_size,
                "D_encoderlayer":[D_size,D_size],
                "C_encoderlayer":[DinputDim - D_size,DinputDim - D_size],
                "D_decoderlayer":[D_size,D_size],
                "C_decoderlayer":[DinputDim - D_size,DinputDim - D_size],
            },
            "inputDim": DinputDim,
            "layer": [DinputDim,DinputDim,1],
            "Optionfunc": torch.optim.Adam,
#             "Optionfunc": dadapt_adam.DAdaptAdam,
            "argparam": argparam,
            "DualVAEpath":DualVAE
        },
        "SingleVAE":{
                    "filename": filename,
                    "testname": testname,
                    "lr": 1e-3,
                    "epochs": 1200,
                    "modelarg":{
                        "C_infeature":DinputDim+1,
                        "latent_size":latent_size,
                        "C_encoderlayer":[DinputDim+1,DinputDim+1],
                        "C_decoderlayer":[DinputDim+1,DinputDim+1],
                    },
                    # "inputDim": DinputDim,
                    # "layer": [DinputDim,DinputDim,1],
                    "Optionfunc": torch.optim.Adam,
                    "argparam": argparam,
                    "SingleVAEpath":DualVAE
        },
        "cycleMedGANtrainer":{
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": Glayer,
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": AEpath,
            "superarg":[0.0001,0.0001,0.0001]   #alph,bate,gamm
        },
        "cycleGANtrainer":{
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": Glayer+[DinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "superarg":[0.0001,0.0001,0.0001]   #alph,bate,gamm
        },
        "RGANtrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": [GinputDim,GinputDim,GinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier":classifierpath,
            "superarg":[0.0001,0.0001,0.0001]   #alph,bate,gamm
        },
        "RGAN_ncTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": [GinputDim,GinputDim,GinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier":classifierpath,
            "superarg":[0.0001,0.0001,0.0001]   #alph,bate,gamm
        },
        "cycleRGANConsistTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": [GinputDim, GinputDim, GinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier": classifierpath,
            "superarg":[0.0001,0.0001,0.0001]   #alph,bate,gamm
        },
        "cycleRGANTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": [GinputDim, GinputDim, GinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier": classifierpath,
            "superarg": [0.0001, 0.0001, 0.0001]  # alph,bate,gamm
        },
        "cycleRGAN_ncTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": GinputDim,
            "Glayer": [GinputDim, GinputDim, GinputDim],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier": classifierpath,
            "superarg": [0.0001, 0.0001, 0.0001]  # alph,bate,gamm
        },
        "Dual_RGANTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": latent_size,
            "Glayer": [latent_size,latent_size,latent_size],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier":classifierpath,
            "superarg":[0.0001,0.0001,0.0001],   #alph,bate,gamm
            "DualVAEpath":DualVAE
        },
        "Dual_cycleRGANTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": latent_size,
            "Glayer": [latent_size,latent_size,latent_size],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier":classifierpath,
            "superarg":[0.0001,0.0001,0.0001],   #alph,bate,gamm
            "DualVAEpath":DualVAE
        },
        "Dual_cycleRGANConsistTrainer": {
            "Gclassname": cyclemedganGenerator,
            "GinputDim": latent_size,
            "Glayer": [latent_size,latent_size,latent_size],
            "Dclassname": cyclemedganDiscriminator,
            "DinputDim": DinputDim,
            "Dlayer": Dlayer,
            "Optionfunc": torch.optim.Adam,
            "argparam": argparam,
            "AEpath": None,
            "Classifier":classifierpath,
            "superarg":[0.0001,0.0001,0.0001],   #alph,bate,gamm
            "DualVAEpath":DualVAE
        },
        "EMRAE": {
            "filename": filename,
            "testname": testname,
            "lr": 1e-3,
            "epochs": 300,
            "Elayer": [compressDim],
            "Dlayer": [DinputDim]
        },
#         "EMR_RGANTrainer": {
#             "Gclassname": emrn_Generator,
#             "GinputDim": emrlayer,
#             "Glayer": Glayer,
# #             "Glayer": [emrlayer, emrlayer, emrlayer],
# #             "Dclassname": cyclemedganDiscriminator,
#             "Dclassname": emr_Discriminator,
#             "DinputDim": DinputDim,
#             "Dlayer": Dlayer,
#             "Optionfunc": torch.optim.Adam,
#             "argparam": argparam,
#             "AEpath": None,
#             "Classifier": classifierpath,
#             "superarg": [0.0001,0.0001, 0.0001],  # alph,bate,gamm
#             "EMRAEpath": EMRAEpath
#         },
#         "EMR_cycleRGANTrainer": {
#             "Gclassname": emrn_Generator,
#             "GinputDim": emrlayer,
#             "Glayer": Glayer,
# #             "Glayer": [emrlayer, emrlayer, emrlayer],
# #             "Dclassname": cyclemedganDiscriminator,
#             "Dclassname": emr_Discriminator,
#             "DinputDim": DinputDim,
#             "Dlayer": Dlayer,
#             "Optionfunc": torch.optim.Adam,
#             "argparam": argparam,
#             "AEpath": None,
#             "Classifier": classifierpath,
#             "superarg": [0.0001, 0.0001, 0.0001],  # alph,bate,gamm
#             "EMRAEpath": EMRAEpath
#         },
#         "EMR_cycleRGANConsistTrainer": {
#             "Gclassname": emrn_Generator,
#             "GinputDim": emrlayer,
#             "Glayer": Glayer,
# #             "Glayer": [emrlayer, emrlayer, emrlayer],
# #             "Dclassname": cyclemedganDiscriminator,
#             "Dclassname": emr_Discriminator,
#             "DinputDim": DinputDim,
#             "Dlayer": Dlayer,
#             "Optionfunc": torch.optim.Adam,
#             "argparam": argparam,
#             "AEpath": None,
#             "Classifier": classifierpath,
#             "superarg": [0.0001, 0.0001, 0.0001],  # alph,bate,gamm
#             "EMRAEpath": EMRAEpath
#         },
    }
}

