# ruff: noqa
import csv
import os
import sys


import torch as torch
from torch import nn
from torch import optim
from model import SmallCNN
from data  import get_dataloaders
from data  import get_hyperparameter
from data  import set_seed
from data  import get_dataloaders_experiment_B_proper
from data  import get_dataloaders_experiment_B
from train import train
from data  import getTest_dataloaders
from torch.utils.data import DataLoader
from typing import Dict, Any
from plot_curves import plot
from torch.optim.lr_scheduler import CosineAnnealingLR



def test_model(model, test_loader): # 수정 요망 wandb 기능 필요.
    print(f"Test Start ! ")

    # 1. 평가모드 전환
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU 세팅
    criterion = nn.CrossEntropyLoss() # 손실함수 정의 (분류 문제)


    model.eval() # 여기서는 epoch이 필요 없다.
    test_loss = 0.0
    correct = 0
    total = 0
    total_loss = 0.0
    # 2. 기울기 계산 비활성화 (평가 시에는 필요 없음)
    with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                
                # 3. 순전파 (Forward)
                outputs = model(x)
                
                # 4. Loss 계산
                loss = criterion(outputs, y)
                
                # 5. Loss 및 Accuracy 누적
                # batch_size를 곱해서 전체 손실 합을 누적 (마지막 배치가 128개가 아닐 수 있으므로)
                total_loss += loss.item() * x.size(0)
                
                # 예측값 구하기 (가장 높은 확률/점수를 가진 클래스 인덱스)
                _, preds = torch.max(outputs, 1)
                correct += (preds == y).sum().item()
                total += y.size(0)

    # 6. 전체 데이터셋에 대한 평균 Loss와 Accuracy 계산
    test_loss = total_loss / total
    test_acc = (correct / total) * 100.0  # 백분율(%)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")
    return test_loss, test_acc



if __name__ == "__main__":
    hyperparameter = get_hyperparameter("configs/baseline_dataleak.yaml")
    set_seed(hyperparameter["seed"])
    wandbOn = os.getenv("CV_WANDB", "0") == "1"
    concept = hyperparameter["concept"]
    if concept == "DataLeak_Proper":
        train_loader, val_loader = get_dataloaders_experiment_B_proper()
        csv_path = "training_log_dataleak_proper.csv"
    elif concept == "DataLeak_Wrong":
        train_loader, val_loader = get_dataloaders_experiment_B()
        csv_path = "training_log_dataleak_wrong.csv"
    else:
        raise ValueError("concept must be DataLeak_Proper or DataLeak_Wrong")
    model = train(train_loader, val_loader, hyperparameter, csv_path=csv_path, wandbOn=wandbOn)
    test_model(model, getTest_dataloaders())
