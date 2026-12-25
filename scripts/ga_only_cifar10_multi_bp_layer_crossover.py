import os
import csv
import time
import hashlib
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets
from binaryconnect_cifar10 import BinaryConnectCifar10


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
RUN_NAME = "ga_multi_bp_bn42_52_layer_block_crossover_gen5000_eval20000"
VALIDATION_ARCHIVE_SIZE = 10
BP_SEEDS = tuple(range(42, 53))
RANDOM_INDIVIDUALS = 120
BN_KEYS = tuple(
    f"bn{layer}.{field}"
    for layer in (1, 2, 3)
    for field in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
)


def format_duration(seconds):
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def load_cifar_tensors(dataset, device):
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2023, 0.1994, 0.2010), device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(dataset.data).to(device).permute(0, 3, 1, 2).float().div(255.0)
    x = (x - mean) / std
    if device.type == 'cuda':
        x = x.half()
    x = x.contiguous()
    y = torch.tensor(dataset.targets, device=device)
    return x, y


def install_individual(model, w, bn_state):
    with torch.no_grad():
        offset = 0
        for real_layer, binary_layer in zip(model.layers, model.b_layers):
            size = real_layer.weight.numel()
            layer_w = w[offset:offset + size].view_as(real_layer.weight)
            real_layer.weight.copy_(layer_w)
            binary_layer.weight.copy_(layer_w)
            offset += size

        if offset != w.numel():
            raise ValueError("モデルと遺伝子の重み数が一致しません。")

        for layer_index in (1, 2, 3):
            bn = getattr(model, f"bn{layer_index}")
            for field in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                getattr(bn, field).copy_(bn_state[f"bn{layer_index}.{field}"])


def clone_batchnorm_state(bn_state):
    return {key: value.clone() for key, value in bn_state.items()}


def binary_forward(model, x):
    """BinaryConnectの二値層を、個体ごとに一度設定した重みで評価する。"""
    x = model.pool(model.relu(model.bn1(model.b_conv1(x))))
    x = model.pool(model.relu(model.bn2(model.b_conv2(x))))
    x = model.pool(model.relu(model.bn3(model.b_conv3(x))))
    x = x.reshape(x.size(0), -1)
    return model.b_fc(x)


def evaluate_loaded(model, x, y, eval_batch, device):
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    for s in range(0, len(x), eval_batch):
        xb, yb = x[s:s + eval_batch], y[s:s + eval_batch]
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == 'cuda'),
        ):
            outputs = binary_forward(model, xb)
            loss_sum += nn.functional.cross_entropy(outputs, yb, reduction='sum')
            correct += (outputs.argmax(dim=1) == yb).sum()
    return (correct / len(x)).item(), (loss_sum / len(x)).item()


def evaluate(model, w, bn_state, x, y, eval_batch, device):
    model.eval()
    install_individual(model, w, bn_state)
    with torch.no_grad():
        return evaluate_loaded(model, x, y, eval_batch, device)


def evaluate_folds(model, w, bn_state, x_folds, y_folds, eval_batch, device):
    """個体の状態を一度だけ設定し、全foldをまとめて評価する。"""
    model.eval()
    install_individual(model, w, bn_state)
    fold_counts = [torch.zeros((), device=device) for _ in x_folds]
    fold_correct = [torch.zeros((), device=device) for _ in x_folds]
    fold_loss_sums = [torch.zeros((), device=device) for _ in x_folds]

    with torch.no_grad():
        for fold_index, (x_fold, y_fold) in enumerate(zip(x_folds, y_folds)):
            fold_counts[fold_index] = torch.tensor(len(y_fold), device=device)
            for s in range(0, len(x_fold), eval_batch):
                xb, yb = x_fold[s:s + eval_batch], y_fold[s:s + eval_batch]
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(device.type == 'cuda'),
                ):
                    outputs = binary_forward(model, xb)
                    fold_loss_sums[fold_index] += nn.functional.cross_entropy(
                        outputs, yb, reduction='sum'
                    )
                    fold_correct[fold_index] += (outputs.argmax(dim=1) == yb).sum()

    fold_accs = torch.stack([
        fold_correct[i] / fold_counts[i] for i in range(len(x_folds))
    ]).cpu().tolist()
    fold_losses = torch.stack([
        fold_loss_sums[i] / fold_counts[i] for i in range(len(x_folds))
    ]).cpu().tolist()
    return fold_accs, fold_losses

def make_initial_population(model, population, device):
    """BPの重みとBatchNorm状態を組にして初期個体群を作る。"""
    layer_names = ("conv1", "conv2", "conv3", "fc")
    checkpoint_paths = [
        os.path.join(OUTPUT_DIR, f"BP_{seed}.pt") for seed in BP_SEEDS
    ]
    missing_paths = [path for path in checkpoint_paths if not os.path.isfile(path)]
    if missing_paths:
        raise FileNotFoundError(
            "初期集団に必要なBPチェックポイントがありません: "
            + ", ".join(missing_paths)
        )
    if RANDOM_INDIVIDUALS >= population:
        raise ValueError("RANDOM_INDIVIDUALSはpopulationより小さくしてください。")

    bp_individuals = population - RANDOM_INDIVIDUALS
    base_count, remainder = divmod(bp_individuals, len(checkpoint_paths))
    individuals_per_checkpoint = [
        base_count + (1 if i < remainder else 0)
        for i in range(len(checkpoint_paths))
    ]

    n_weight = sum(layer.weight.numel() for layer in model.layers)
    population_w = torch.empty(population, n_weight, device=device)
    population_bn = []
    bn_profiles = []
    write_index = 0

    for checkpoint_path, individual_count in zip(
        checkpoint_paths, individuals_per_checkpoint
    ):
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        state_dict = checkpoint["model_state_dict"]
        layer_weights = []

        missing_bn = [key for key in BN_KEYS if key not in state_dict]
        if missing_bn:
            raise KeyError(
                f"{checkpoint_path} にBatchNorm状態がありません: "
                + ", ".join(missing_bn)
            )
        bn_state = {
            key: state_dict[key].to(device).clone()
            for key in BN_KEYS
        }
        bn_profiles.append(bn_state)

        for layer_name, layer in zip(layer_names, model.layers):
            key = f"{layer_name}.weight"
            if key not in state_dict:
                raise KeyError(f"{checkpoint_path} に {key} がありません。")
            weight = state_dict[key]
            if weight.shape != layer.weight.shape:
                raise ValueError(
                    f"{checkpoint_path} の {key} の形状がモデルと一致しません。"
                )
            layer_weights.append(weight.reshape(-1))

        base_w = torch.cat(layer_weights)
        base_w = torch.where(base_w >= 0, 1.0, -1.0).to(device)

        # BPチェックポイントの二値重みを基準個体として1体残す。
        population_w[write_index] = base_w
        population_bn.append(clone_batchnorm_state(bn_state))
        write_index += 1

        # 残りは追加GAと同じ比率の突然変異率で基準個体から生成する。
        mutant_count = individual_count - 1
        low_end = int(mutant_count * 0.7)
        medium_end = int(mutant_count * 0.9)
        for mutant_index in range(mutant_count):
            if mutant_index < low_end:
                mutation_rate = 0.0001
            elif mutant_index < medium_end:
                mutation_rate = 0.001
            else:
                mutation_rate = 0.01

            individual = base_w.clone()
            mutation_mask = torch.rand(n_weight, device=device) < mutation_rate
            individual[mutation_mask] *= -1.0
            population_w[write_index] = individual
            population_bn.append(clone_batchnorm_state(bn_state))
            write_index += 1

    # 一部はBP重みに依存しないランダム個体として探索の幅を残す。
    population_w[write_index:] = torch.where(
        torch.rand(population - write_index, n_weight, device=device) < 0.5,
        -1.0,
        1.0,
    )
    for _ in range(population - write_index):
        profile_index = int(np.random.randint(len(bn_profiles)))
        population_bn.append(clone_batchnorm_state(bn_profiles[profile_index]))

    print(
        f"初期集団: BP seed {BP_SEEDS[0]}〜{BP_SEEDS[-1]}由来 "
        f"{bp_individuals}体（重みとBatchNormを継承） + "
        f"ランダム {RANDOM_INDIVIDUALS}体（BatchNormはBP seedから割当）",
        flush=True,
    )
    return population_w, population_bn


def tournament_select(scores, losses, k):
    """
    
    """
    candidates = np.random.choice(len(scores), k, replace=False)
    best_idx = candidates[0]

    for i in candidates:
        if scores[i] > scores[best_idx] or (scores[i] == scores[best_idx] and losses[i] < losses[best_idx]):
            best_idx = i

    return best_idx


def genetic_algorithm(
    model, x_train_all, y_train_all,
    train_indices, validation_indices, device, eval_size, x_test, y_test
):
    """
    
    """
    population = 1000
    generations = 5000
    elite_size = 50
    random_seed = 42

    torch.manual_seed(random_seed)
    np.random.seed (random_seed)
    # 画像抽出専用の乱数生成器
    data_generator = torch.Generator().manual_seed(random_seed)

    # 初期個体を作成
    population_w, population_bn = make_initial_population(model, population, device)

    n_weight = 0
    layer_spans = []
    for layer in model.layers:
        layer_size = layer.weight.numel()
        layer_spans.append((n_weight, n_weight + layer_size))
        n_weight += layer_size

    history = []
    validation_sel = torch.tensor(validation_indices, device=device)
    x_validation = x_train_all[validation_sel]
    y_validation = y_train_all[validation_sel]
    x_validation_folds = torch.tensor_split(x_validation, 4, dim=0)
    y_validation_folds = torch.tensor_split(y_validation, 4, dim=0)
    validation_archive = []
    archive_path = os.path.join(OUTPUT_DIR, f"{RUN_NAME}_top{VALIDATION_ARCHIVE_SIZE}.pt")

    # 全個体を評価
    for gen in range(generations + 1):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        generation_start = time.perf_counter()

        # GA用データから重複なしで評価画像を選ぶ
        order = torch.randperm(
            len(train_indices),
            generator=data_generator
        )[:eval_size].tolist()

        # CIFAR-10データセット内の画像番号に変換
        indices = [train_indices[i] for i in order]

        # 今回の世代で使う画像とラベル
        sel = torch.tensor(indices, device=device)
        x_eval = x_train_all[sel]
        y_eval = y_train_all[sel]

        x_eval_folds = torch.tensor_split(x_eval, 4, dim=0)
        y_eval_folds = torch.tensor_split(y_eval, 4, dim=0)

        # 前の世代から持ち越した候補を、
        # 今回の画像で評価し直す

        scores = []
        mean_accuracies = []
        accuracy_stds = []
        losses = []

        for i in range(population):
            fold_accs, fold_losses = evaluate_folds(
                model, population_w[i], population_bn[i],
                x_eval_folds, y_eval_folds, 500, device
            )

            mean_acc = float(np.mean(fold_accs))
            accuracy_std = float(np.std(fold_accs))
            mean_loss = float(np.mean(fold_losses))
            robust_score = mean_acc - 0.5 * accuracy_std

            scores.append(robust_score)
            mean_accuracies.append(mean_acc)
            accuracy_stds.append(accuracy_std)
            losses.append(mean_loss)

        # 安定性スコアの降順、同率なら平均Lossの昇順
        ranked_indices = sorted(
            range(population),
            key=lambda i: (scores[i], -losses[i]),
            reverse=True
        )

        # この世代で最も良い個体
        best_idx = ranked_indices[0]
        best_w = population_w[best_idx].clone()
        best_bn = clone_batchnorm_state(population_bn[best_idx])

        best_acc = mean_accuracies[best_idx]
        best_std = accuracy_stds[best_idx]
        best_score = scores[best_idx]
        best_loss = losses[best_idx]

        # 固定した検証用データ4群で、各世代のGA最良個体を確認する。
        val_fold_accs, val_fold_losses = evaluate_folds(
            model, best_w, best_bn,
            x_validation_folds, y_validation_folds, 500, device
        )
        val_acc = float(np.mean(val_fold_accs))
        val_std = float(np.std(val_fold_accs))
        val_loss = float(np.mean(val_fold_losses))
        val_score = val_acc - 0.5 * val_std

        # 世代ごとの推移を記録するため公式テストデータでも評価する。
        # この値は親選択・保存個体の順位付けには使わない。
        test_acc, test_loss = evaluate(
            model, best_w, best_bn, x_test, y_test, 500, device
        )

        # 検証スコア上位の異なる個体を保存する。検証スコアは親選択には使わない。
        fingerprint_hash = hashlib.sha1(best_w.detach().cpu().numpy().tobytes())
        for key in sorted(best_bn):
            fingerprint_hash.update(best_bn[key].detach().cpu().contiguous().numpy().tobytes())
        fingerprint = fingerprint_hash.hexdigest()
        if all(item['fingerprint'] != fingerprint for item in validation_archive):
            validation_archive.append({
                'generation': gen,
                'validation_accuracy': val_acc,
                'validation_accuracy_std': val_std,
                'validation_score': val_score,
                'validation_loss': val_loss,
                'fingerprint': fingerprint,
                'weights': best_w.clone(),
                'batchnorm': clone_batchnorm_state(best_bn),
            })
            validation_archive.sort(
                key=lambda item: (item['validation_score'], -item['validation_loss']),
                reverse=True,
            )
            del validation_archive[VALIDATION_ARCHIVE_SIZE:]
            if any(item['fingerprint'] == fingerprint for item in validation_archive):
                archive_payload = []
                for item in validation_archive:
                    install_individual(model, item['weights'], item['batchnorm'])
                    archive_payload.append({
                        'generation': item['generation'],
                        'validation_accuracy': item['validation_accuracy'],
                        'validation_accuracy_std': item['validation_accuracy_std'],
                        'validation_score': item['validation_score'],
                        'validation_loss': item['validation_loss'],
                        'model_state_dict': {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        },
                    })
                torch.save(archive_payload, archive_path)

        history.append({
            'generation': gen,
            'accuracy': best_acc,
            'accuracy_std': best_std,
            'stability_score': best_score,
            'loss': best_loss,
            'validation_accuracy': val_acc,
            'validation_accuracy_std': val_std,
            'validation_score': val_score,
            'validation_loss': val_loss,
            'test_accuracy': test_acc,
            'test_loss': test_loss,
        })

        # 
        if gen == generations:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            generation_seconds = time.perf_counter() - generation_start
            history[-1]['generation_seconds'] = generation_seconds
            save_csv(history, append=True)
            print(
                f"世代 [{gen}/{generations}] | "
                f"Train Acc: {best_acc * 100:.2f}% | "
                f"Fold SD: {best_std * 100:.3f}pt | "
                f"Stability: {best_score * 100:.2f}% | "
                f"Train Loss: {best_loss:.4f} | "
                f"Val Acc: {val_acc * 100:.2f}% | "
                f"Val Stability: {val_score * 100:.2f}% | "
                f"Test Acc: {test_acc * 100:.2f}% | "
                f"Test Loss: {test_loss:.4f} | "
                f"世代時間: {generation_seconds:.2f}秒",
                flush=True
            )
            break

        # 現在の集団を保存してから次世代を作る
        parent_population = population_w.clone()
        next_population = torch.empty_like(population_w)
        parent_batchnorm = population_bn
        next_batchnorm = [None] * population
        layer_donor_mask = (
            torch.rand(population - elite_size, len(layer_spans), device=device) < 0.5
        ).cpu().tolist()

        # 上位個体をそのまま次世代へ保存
        elite_indices = ranked_indices[:elite_size]

        for next_i, elite_idx in enumerate(elite_indices):
            next_population[next_i] = parent_population[elite_idx].clone()
            next_batchnorm[next_i] = clone_batchnorm_state(parent_batchnorm[elite_idx])

        # 交叉と突然変異
        for i in range(elite_size, population):
            parent1_idx = tournament_select(scores, losses, 6)
            parent2_idx = tournament_select(scores, losses, 6)

            # 同じ個体同士の交叉を避ける
            while parent2_idx == parent1_idx:
                parent2_idx = tournament_select(scores, losses, 6)

            # 層全体を単位に交叉し、畳み込み層のBatchNorm状態も同じ親から継承。
            child = torch.empty_like(parent_population[parent1_idx])
            child_bn = {}
            for layer_index, (start, end) in enumerate(layer_spans):
                donor_idx = parent1_idx if layer_donor_mask[i - elite_size][layer_index] else parent2_idx
                child[start:end] = parent_population[donor_idx, start:end]

                # conv1..conv3には対応するbn1..bn3の全状態を同じ親から付ける。
                if layer_index < 3:
                    bn_prefix = f"bn{layer_index + 1}."
                    for key, value in parent_batchnorm[donor_idx].items():
                        if key.startswith(bn_prefix):
                            child_bn[key] = value.clone()

            # 二値重みの符号を突然変異させる
            n_children = population - elite_size
            child_index = i - elite_size

            if child_index < int(n_children * 0.7):
                child_mutation_rate = 0.0001
            elif child_index < int(n_children * 0.9):
                child_mutation_rate = 0.001
            else:
                child_mutation_rate = 0.01

            mutation_mask = torch.rand(n_weight, device=device) < child_mutation_rate
            child[mutation_mask] *= -1.0
            next_population[i] = child
            next_batchnorm[i] = child_bn

        # 新しい集団に更新
        population_w = next_population
        population_bn = next_batchnorm

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        generation_seconds = time.perf_counter() - generation_start
        history[-1]['generation_seconds'] = generation_seconds
        save_csv(history, append=True)
        print(
            f"世代 [{gen}/{generations}] | "
            f"Train Acc: {best_acc * 100:.2f}% | "
            f"Fold SD: {best_std * 100:.3f}pt | "
            f"Stability: {best_score * 100:.2f}% | "
            f"Train Loss: {best_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"Val Stability: {val_score * 100:.2f}% | "
            f"Test Acc: {test_acc * 100:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"世代時間: {generation_seconds:.2f}秒",
            flush=True
        )


    if not validation_archive:
        raise RuntimeError("検証個体アーカイブが空です。")
    best_item = validation_archive[0]
    final_best_w = best_item['weights']
    final_best_bn = best_item['batchnorm']
    evaluate(model, final_best_w, final_best_bn, x_validation, y_validation, 500, device)
    print(
        f"\n検証上位個体を {archive_path} に保存しました。 "
        f"上位 {len(validation_archive)} 体、最良世代 {best_item['generation']}、"
        f"検証安定性 {best_item['validation_score'] * 100:.2f}%"
    )

    return (
        final_best_w, final_best_bn, history,
        best_item['validation_accuracy'], best_item['validation_accuracy_std'],
        best_item['validation_score'], best_item['validation_loss'],
    )
    
    
def save_csv(history, final_metrics=None, append=False):
    """世代ごとのGAスコアと、最後の検証・保留データ評価を保存する。"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, f"{RUN_NAME}.csv")
    write_header = not append or not os.path.isfile(csv_path)

    with open(csv_path, 'a' if append else 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow([
                'stage',
                'generation',
                'train_accuracy_percent',
                'train_accuracy_std_percent',
                'stability_score_percent',
                'train_loss',
                'validation_accuracy_percent',
                'validation_accuracy_std_percent',
                'validation_stability_score_percent',
                'validation_loss',
                'test_accuracy_percent',
                'test_loss',
                'holdout_accuracy_percent',
                'holdout_loss'
            ])

        if final_metrics is not None:
            writer.writerow([
                'after_ga', '', '', '', '', '',
                final_metrics['validation_accuracy'] * 100,
                final_metrics['validation_accuracy_std'] * 100,
                final_metrics['validation_score'] * 100,
                final_metrics['validation_loss'],
                final_metrics['test_accuracy'] * 100,
                final_metrics['test_loss'],
                final_metrics['holdout_accuracy'] * 100,
                final_metrics['holdout_loss'],
            ])
        else:
            history_rows = history[-1:] if append else history
            for h in history_rows:
                writer.writerow([
                    'generation',
                    h['generation'],
                    h['accuracy'] * 100,
                    h['accuracy_std'] * 100,
                    h['stability_score'] * 100,
                    h['loss'],
                    h['validation_accuracy'] * 100,
                    h['validation_accuracy_std'] * 100,
                    h['validation_score'] * 100,
                    h['validation_loss'],
                    h['test_accuracy'] * 100,
                    h['test_loss'],
                    '', '',
                ])


def main():
    program_start = time.perf_counter()

    eval_size = 20000

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用デバイス: {device}")

    model = BinaryConnectCifar10().to(device)

    train_dataset = datasets.CIFAR10('./data', train=True, download=True)
    test_dataset = datasets.CIFAR10('./data', train=False, download=True)
    x_train_all, y_train_all = load_cifar_tensors(train_dataset, device)
    x_test, y_test = load_cifar_tensors(test_dataset, device)
    

    # 進化用40,000枚、各世代の検証用5,000枚、最後の確認用5,000枚
    ga_train_indices = list(range(40000))
    ga_selection_indices = list(range(40000, 45000))
    ga_holdout_indices = list(range(45000, 50000))

    # GA実行とGA後の評価
    (best_w, best_bn, history, validation_acc, validation_std,
     validation_score, validation_loss) = genetic_algorithm(
        model, x_train_all, y_train_all,
        ga_train_indices, ga_selection_indices, device, eval_size, x_test, y_test
    )
    holdout_sel = torch.tensor(ga_holdout_indices, device=device)
    x_holdout = x_train_all[holdout_sel]
    y_holdout = y_train_all[holdout_sel]
    holdout_acc, holdout_loss = evaluate(
        model, best_w, best_bn, x_holdout, y_holdout, 500, device
    )
    final_test_acc, final_test_loss = evaluate(
        model, best_w, best_bn, x_test, y_test, 500, device
    )

    print(f"検証精度: {validation_acc * 100:.2f}%")
    print(f"検証安定性スコア: {validation_score * 100:.2f}%")
    print(f"選択個体の公式テスト精度: {final_test_acc * 100:.2f}%")
    print(f"最終確認用5,000枚の精度: {holdout_acc * 100:.2f}%")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(OUTPUT_DIR, f"{RUN_NAME}.pt")
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)
    print(f"最終モデルを '{checkpoint_path}' に保存しました。")

    generations = [h['generation'] for h in history]

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(
        generations,
        [h['accuracy'] * 100 for h in history],
        color='tab:green',
        label='Sampled Training Accuracy'
    )
    plt.plot(
        generations,
        [h['validation_accuracy'] * 100 for h in history],
        color='tab:blue',
        label='Fixed Validation Accuracy'
    )
    plt.plot(
        generations,
        [h['test_accuracy'] * 100 for h in history],
        color='tab:purple',
        label='Official Test Accuracy'
    )
    plt.xlabel('Generation')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy by Generation')
    plt.grid(True)
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(
        generations,
        [h['loss'] for h in history],
        color='tab:red',
        label='Sampled Training Loss'
    )
    plt.plot(
        generations,
        [h['validation_loss'] for h in history],
        color='tab:orange',
        label='Fixed Validation Loss'
    )
    plt.plot(
        generations,
        [h['test_loss'] for h in history],
        color='tab:brown',
        label='Official Test Loss'
    )
    plt.xlabel('Generation')
    plt.ylabel('Loss')
    plt.title('Loss by Generation')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    graph_path = os.path.join(OUTPUT_DIR, f"{RUN_NAME}.png")
    plt.savefig(graph_path, dpi=300)
    plt.close()

    print(f"グラフを '{graph_path}' に保存しました。")

    save_csv(history, {
        'validation_accuracy': validation_acc,
        'validation_accuracy_std': validation_std,
        'validation_score': validation_score,
        'validation_loss': validation_loss,
        'test_accuracy': final_test_acc,
        'test_loss': final_test_loss,
        'holdout_accuracy': holdout_acc,
        'holdout_loss': holdout_loss,
    }, append=True)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    print(
        f"全体の実行時間: {format_duration(time.perf_counter() - program_start)}",
        flush=True
    )

if __name__ == '__main__':
    main()

