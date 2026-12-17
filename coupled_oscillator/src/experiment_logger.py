from pathlib import Path
import csv
from datetime import datetime

def append_experiment_log(experiment,
    rms_error,
    max_error,
    h_error,
    p_error,
    l_error,
    best_train_loss,
    best_test_loss,
    best_train_step,
    best_test_step,

    folder_name):
   
    log_file = Path("results") / "experiment_log.csv"

    if not log_file.exists():
        with open(log_file, "w", newline="") as f:
          writer = csv.writer(f)

          writer.writerow([
             "Experiment",
             "Date",
             "Description",
             "Learning_Rate",
             "Epochs",
             "Lambda_eq",
             "Lambda_H",
             "Lambda_L",
             "RMS_Error",
             "Max_Error",
             "Hamiltonian_Error",
             "Linear_Momentum_Error",
             "Angular_Momentum_Error",
             "Best_Train_Loss",
             "Best_Test_Loss",
             "Best_Train_Step",
             "Best_Test_Step",
             "Folder"
         ])
    with open(log_file, "a", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            experiment["name"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            experiment["description"],
            experiment["learning_rate"],
            experiment["epochs"],
            experiment["lambda_eq"],
            experiment["lambda_H"],
            experiment["lambda_L"],
            rms_error,
            max_error,
            h_error,
            p_error,
            l_error,
            best_train_loss,
            best_test_loss,
            best_train_step,
            best_test_step,
            folder_name
            ])