# Cell 8 Train One Epoch
# ============================================================
#
# このセルの役割:
#
#   train_loaderを1周し、モデルを1エポック学習する
#   汎用関数を作成します。
#
# モデル固有の出力解釈、target変換、Loss計算は、
# Cell 5で作成されたcriterionが担当します。
#
# Configから受け取る定数:
#
#   なし
#
# 前のセルから受け取るもの:
#
#   model
#   train_loader
#   criterion
#   optimizer
#   DEVICE
#
# 後続セルへ渡す関数:
#
#   train_one_epoch()
#
# 1バッチの処理順序:
#
#   勾配のリセット
#   -> モデルへ画像を入力（順伝播）
#   -> Loss計算
#   -> 勾配計算（逆伝播）
#   -> パラメータ更新
#
# 返り値はバッチごとのLossの平均です。
# 画像数ではなくバッチ数で割るため、
# 最終バッチの画像数が少ない場合も同じ重みで平均されます。
#
# ============================================================


import torch


# ============================================================
# Train One Epoch
# ============================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
):
    """train_loaderを1周し、1エポックの平均Lossを返します。"""
    # 学習モードへ切り替えます。
    # BatchNormがバッチ統計を使うようになります。
    model.train()

    loss_totals = {
        "loss": 0.0,
        "box_loss": 0.0,
        "objectness_loss": 0.0,
        "classification_loss": 0.0,
    }

    for images, targets in train_loader:
        images = torch.stack(
            images,
            dim=0,
        ).to(
            device,
            non_blocking=True,
        )

        # 前バッチの勾配をリセットします。
        # 勾配は加算される仕組みのため、毎回消す必要があります。
        # set_to_none=Trueは、0で埋めるより高速でメモリ効率も良い方法です。
        optimizer.zero_grad(
            set_to_none=True
        )

        model_output = model(images)

        loss_result = criterion(
            model_output=model_output,
            targets=targets,
            image_height=images.shape[-2],
            image_width=images.shape[-1],
        )

        # Lossから各パラメータの勾配を計算し、更新します。
        loss_result["loss"].backward()
        optimizer.step()

        # 記録用にLossを数値へ変換して合計します。
        # detach()で計算グラフから切り離し、
        # 不要なメモリ保持を防ぎます。
        for loss_name in loss_totals:
            loss_totals[loss_name] += (
                loss_result[loss_name]
                .detach()
                .item()
            )

    num_batches = len(train_loader)

    return {
        loss_name: loss_total / num_batches
        for loss_name, loss_total in loss_totals.items()
    }
