import sys
import os

import numpy as np
import re

"""
评估工具模块。

主要提供：
- 反欺诈任务的 EER / t-DCF 相关计算；
- 按说话人、情感等维度的细分统计；
- 结果写盘与终端打印。
"""

# 定义情绪映射
emo_mapping = {
    "Happy": 0,
    "Surprise": 1,
    "Neutral": 2,
    "Angry": 3,
    "Sad": 4
}
def extract_emotions(filename):
    """
    提取文件名中的情绪标签
    :param filename: str, 如 'S2_Neutral2Happy_0001_000327.wav'
    :return: tuple, (起始情绪, 目标情绪)
    """
    # 去掉文件后缀
    filename = filename.replace('.wav', '')
    pattern = re.compile(r'_(Sad|Happy|Neutral|Angry|Surprise)2?(Sad|Happy|Neutral|Angry|Surprise)?_')
    # 匹配格式 "Neutral2Happy" 或单一情绪 "Neutral"
    match = pattern.search(filename)
    
    if match:
        emotion_start = match.group(1)  # 第一个情绪
        emotion_end = match.group(2) if match.group(2) else emotion_start  # 如果没有变化，起始和目标相同
        return emotion_start, emotion_end
    else:
        return None, None  # 如果匹配失败
    
def calculate_tDCF_EER(cm_scores_file,
                       asv_score_file,
                       output_file,
                       printout=True):
    """
    计算并输出反欺诈评估结果（含 EER 与分组统计）。

    参数：
    - cm_scores_file: 当前模型输出分数文件
    - asv_score_file: ASV 分数文件（当前实现中保留接口）
    - output_file: 结果写出路径
    - printout: 是否写文件并打印摘要
    """
    # Replace CM scores with your own scores or provide score file as the
    # first argument.
    # cm_scores_file =  'score_cm.txt'
    # Replace ASV scores with organizers' scores or provide score file as
    # the second argument.
    # asv_score_file = 'ASVspoof2019.LA.asv.eval.gi.trl.scores.txt'

    # Fix tandem detection cost function (t-DCF) parameters
    Pspoof = 0.05
    cost_model = {
        'Pspoof': Pspoof,  # Prior probability of a spoofing attack
        'Ptar': (1 - Pspoof) * 0.99,  # Prior probability of target speaker
        'Pnon': (1 - Pspoof) * 0.01,  # Prior probability of nontarget speaker
        'Cmiss': 1,  # Cost of ASV system falsely rejecting target speaker
        'Cfa': 10,  # Cost of ASV system falsely accepting nontarget speaker
        'Cmiss_asv': 1,  # Cost of ASV system falsely rejecting target speaker
        'Cfa_asv':
        10,  # Cost of ASV system falsely accepting nontarget speaker
        'Cmiss_cm': 1,  # Cost of CM system falsely rejecting target speaker
        'Cfa_cm': 10,  # Cost of CM system falsely accepting spoof
    }

    # Load organizers' ASV scores
    #asv_data = np.genfromtxt(asv_score_file, dtype=str)
    # asv_sources = asv_data[:, 0]
    #asv_keys = asv_data[:, 1]
    #asv_scores = asv_data[:, 2].astype(np.float)

    # Load CM scores
    cm_data = np.genfromtxt(cm_scores_file, dtype=str)
    cm_utt_id = cm_data[:, 0]
    cm_sources = cm_data[:, 1]
    cm_keys = cm_data[:, 2]
    cm_scores = cm_data[:, 3].astype(np.float64)
    
    # 提取说话人ID和情绪信息
    speaker_ids = []
    emotion_starts = []
    emotion_ends = []
    
    for filename in cm_utt_id:
        # 提取说话人ID - 从文件名中提取
        if filename.startswith('E'):  # 伪造音频，如 S6_Sad2Angry_0018_001285.wav
            # 从文件名中提取说话人ID，如 S6_Sad2Angry_0018_001285.wav 中的 0018
            parts = filename.split('_')
            if len(parts) >= 3:
                speaker_id = parts[2]  # 0018
            else:
                speaker_id = "unknown"
        else:  # 真实音频，如 0018_Surprise_001539.wav
            # 从文件名中提取说话人ID，如 0018_Surprise_001539.wav 中的 0018
            parts = filename.split('_')
            if len(parts) >= 1:
                speaker_id = parts[0]  # 0018
            else:
                speaker_id = "unknown"
        
        speaker_ids.append(speaker_id)
        
        # 提取情绪信息
        emo_start, emo_end = extract_emotions(filename)
        emotion_starts.append(emo_start)
        emotion_ends.append(emo_end)
    
    speaker_ids = np.array(speaker_ids)
    emotion_starts = np.array(emotion_starts)
    emotion_ends = np.array(emotion_ends)
    
    # 计算真实音频和伪造音频的识别准确率
    # 假设分数大于0为真实音频预测，小于0为伪造音频预测
    threshold = 0.0
    
    # 真实音频的识别准确率
    bonafide_scores = cm_scores[cm_keys == 'bonafide']
    bonafide_correct = np.sum(bonafide_scores > threshold)
    bonafide_total = len(bonafide_scores)
    bonafide_accuracy = bonafide_correct / bonafide_total if bonafide_total > 0 else 0
    
    # 伪造音频的识别准确率
    spoof_scores = cm_scores[cm_keys == 'spoof']
    spoof_correct = np.sum(spoof_scores < threshold)
    spoof_total = len(spoof_scores)
    spoof_accuracy = spoof_correct / spoof_total if spoof_total > 0 else 0
    
    # 总体准确率
    total_correct = bonafide_correct + spoof_correct
    total_samples = bonafide_total + spoof_total
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    # 计算不同说话人的EER
    unique_speakers = np.unique(speaker_ids)
    speaker_eers = {}
    
    for speaker in unique_speakers:
        if speaker != "unknown":
            # 获取该说话人的所有样本
            speaker_mask = speaker_ids == speaker
            speaker_bonafide = cm_scores[(cm_keys == 'bonafide') & speaker_mask]
            speaker_spoof = cm_scores[(cm_keys == 'spoof') & speaker_mask]
            
            if len(speaker_bonafide) > 0 and len(speaker_spoof) > 0:
                speaker_eer = compute_eer(speaker_bonafide, speaker_spoof)[0]
                speaker_eers[speaker] = speaker_eer * 100
            else:
                speaker_eers[speaker] = None
    
    # 计算不同原始情感的EER
    unique_emotion_starts = np.unique([e for e in emotion_starts if e is not None])
    emotion_start_eers = {}
    
    for emotion in unique_emotion_starts:
        if emotion is not None:
            # 获取该原始情感的所有样本
            emotion_mask = emotion_starts == emotion
            emotion_bonafide = cm_scores[(cm_keys == 'bonafide') & emotion_mask]
            emotion_spoof = cm_scores[(cm_keys == 'spoof') & emotion_mask]
            
            if len(emotion_bonafide) > 0 and len(emotion_spoof) > 0:
                emotion_eer = compute_eer(emotion_bonafide, emotion_spoof)[0]
                emotion_start_eers[emotion] = emotion_eer * 100
            else:
                emotion_start_eers[emotion] = None
    
    # 计算不同目标情感的EER
    unique_emotion_ends = np.unique([e for e in emotion_ends if e is not None])
    emotion_end_eers = {}
    
    for emotion in unique_emotion_ends:
        if emotion is not None:
            # 获取该目标情感的所有样本
            emotion_mask = emotion_ends == emotion
            emotion_bonafide = cm_scores[(cm_keys == 'bonafide') & emotion_mask]
            emotion_spoof = cm_scores[(cm_keys == 'spoof') & emotion_mask]
            
            if len(emotion_bonafide) > 0 and len(emotion_spoof) > 0:
                emotion_eer = compute_eer(emotion_bonafide, emotion_spoof)[0]
                emotion_end_eers[emotion] = emotion_eer * 100
            else:
                emotion_end_eers[emotion] = None
    
    # Extract bona fide (real human) and spoof scores from the CM scores
    bona_cm = cm_scores[cm_keys == 'bonafide']
    spoof_cm = cm_scores[cm_keys == 'spoof']

    # EERs of the standalone systems and fix ASV operating point to
    # EER threshold
    #eer_asv, asv_threshold = compute_eer(tar_asv, non_asv)
    eer_cm = compute_eer(bona_cm, spoof_cm)[0]

    attack_types = (
        [f'E{_id:d}' for _id in range(1, 6)] +
        [f'S{_id:d}' for _id in range(3, 8)]
    )
    if printout:
        spoof_cm_breakdown = {
            attack_type: cm_scores[cm_sources == attack_type]
            for attack_type in attack_types
        }

        eer_cm_breakdown = {
            attack_type: compute_eer(bona_cm,
                                     spoof_cm_breakdown[attack_type])[0]
            for attack_type in attack_types
        }

    if printout:
        with open(output_file, "w") as f_res:
            f_res.write('\n=== 识别准确率 ===\n')
            f_res.write(f'真实音频识别准确率: {bonafide_accuracy:.4f} ({bonafide_correct}/{bonafide_total})\n')
            f_res.write(f'伪造音频识别准确率: {spoof_accuracy:.4f} ({spoof_correct}/{spoof_total})\n')
            f_res.write(f'总体识别准确率: {overall_accuracy:.4f} ({total_correct}/{total_samples})\n')
            
            f_res.write('\n=== 不同说话人EER ===\n')
            for speaker, eer in speaker_eers.items():
                if eer is not None:
                    f_res.write(f'说话人 {speaker}: {eer:.4f}%\n')
                else:
                    f_res.write(f'说话人 {speaker}: 数据不足\n')
            
            f_res.write('\n=== 不同原始情感EER ===\n')
            for emotion, eer in emotion_start_eers.items():
                if eer is not None:
                    f_res.write(f'原始情感 {emotion}: {eer:.4f}%\n')
                else:
                    f_res.write(f'原始情感 {emotion}: 数据不足\n')
            
            f_res.write('\n=== 不同目标情感EER ===\n')
            for emotion, eer in emotion_end_eers.items():
                if eer is not None:
                    f_res.write(f'目标情感 {emotion}: {eer:.4f}%\n')
                else:
                    f_res.write(f'目标情感 {emotion}: 数据不足\n')
            
            f_res.write('\n=== 系统性能 ===\n')
            f_res.write('\nCM SYSTEM\n')
            f_res.write('\tEER\t\t= {:8.9f} % '
                        '(Equal error rate for countermeasure)\n'.format(
                            eer_cm * 100))

            f_res.write('\nTANDEM\n')
            #f_res.write('\tmin-tDCF\t\t= {:8.9f}\n'.format(min_tDCF))

            f_res.write('\nBREAKDOWN CM SYSTEM\n')
            for attack_type in attack_types:
                _eer = eer_cm_breakdown[attack_type] * 100
                f_res.write(
                    f'\tEER {attack_type}\t\t= {_eer:8.9f} % (Equal error rate for {attack_type}\n'
                )
        with open(output_file, "r", encoding="utf-8") as f_out:
            print(f_out.read())

    return eer_cm * 100

def obtain_asv_error_rates(tar_asv, non_asv, spoof_asv, asv_threshold):

    # False alarm and miss rates for ASV
    Pfa_asv = sum(non_asv >= asv_threshold) / non_asv.size
    Pmiss_asv = sum(tar_asv < asv_threshold) / tar_asv.size

    # Rate of rejecting spoofs in ASV
    if spoof_asv.size == 0:
        Pmiss_spoof_asv = None
    else:
        Pmiss_spoof_asv = np.sum(spoof_asv < asv_threshold) / spoof_asv.size

    return Pfa_asv, Pmiss_asv, Pmiss_spoof_asv


def compute_det_curve(target_scores, nontarget_scores):

    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate(
        (np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    # Sort labels based on scores
    indices = np.argsort(all_scores, kind='mergesort')
    labels = labels[indices]

    # Compute false rejection and false acceptance rates
    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - \
        (np.arange(1, n_scores + 1) - tar_trial_sums)

    # false rejection rates
    frr = np.concatenate(
        (np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums /
                          nontarget_scores.size))  # false acceptance rates
    # Thresholds are the sorted scores
    thresholds = np.concatenate(
        (np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))

    return frr, far, thresholds


def compute_eer(target_scores, nontarget_scores):
    """ Returns equal error rate (EER) and the corresponding threshold. """
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    eer = np.mean((frr[min_index], far[min_index]))
    return eer, thresholds[min_index]


def compute_tDCF(bonafide_score_cm, spoof_score_cm, Pfa_asv, Pmiss_asv,
                 Pmiss_spoof_asv, cost_model, print_cost):
    """
    Compute Tandem Detection Cost Function (t-DCF) [1] for a fixed ASV system.
    In brief, t-DCF returns a detection cost of a cascaded system of this form,

      Speech waveform -> [CM] -> [ASV] -> decision

    where CM stands for countermeasure and ASV for automatic speaker
    verification. The CM is therefore used as a 'gate' to decided whether or
    not the input speech sample should be passed onwards to the ASV system.
    Generally, both CM and ASV can do detection errors. Not all those errors
    are necessarily equally cost, and not all types of users are necessarily
    equally likely. The tandem t-DCF gives a principled with to compare
    different spoofing countermeasures under a detection cost function
    framework that takes that information into account.

    INPUTS:

      bonafide_score_cm   A vector of POSITIVE CLASS (bona fide or human)
                          detection scores obtained by executing a spoofing
                          countermeasure (CM) on some positive evaluation trials.
                          trial represents a bona fide case.
      spoof_score_cm      A vector of NEGATIVE CLASS (spoofing attack)
                          detection scores obtained by executing a spoofing
                          CM on some negative evaluation trials.
      Pfa_asv             False alarm (false acceptance) rate of the ASV
                          system that is evaluated in tandem with the CM.
                          Assumed to be in fractions, not percentages.
      Pmiss_asv           Miss (false rejection) rate of the ASV system that
                          is evaluated in tandem with the spoofing CM.
                          Assumed to be in fractions, not percentages.
      Pmiss_spoof_asv     Miss rate of spoof samples of the ASV system that
                          is evaluated in tandem with the spoofing CM. That
                          is, the fraction of spoof samples that were
                          rejected by the ASV system.
      cost_model          A struct that contains the parameters of t-DCF,
                          with the following fields.

                          Ptar        Prior probability of target speaker.
                          Pnon        Prior probability of nontarget speaker (zero-effort impostor)
                          Psoof       Prior probability of spoofing attack.
                          Cmiss_asv   Cost of ASV falsely rejecting target.
                          Cfa_asv     Cost of ASV falsely accepting nontarget.
                          Cmiss_cm    Cost of CM falsely rejecting target.
                          Cfa_cm      Cost of CM falsely accepting spoof.

      print_cost          Print a summary of the cost parameters and the
                          implied t-DCF cost function?

    OUTPUTS:

      tDCF_norm           Normalized t-DCF curve across the different CM
                          system operating points; see [2] for more details.
                          Normalized t-DCF > 1 indicates a useless
                          countermeasure (as the tandem system would do
                          better without it). min(tDCF_norm) will be the
                          minimum t-DCF used in ASVspoof 2019 [2].
      CM_thresholds       Vector of same size as tDCF_norm corresponding to
                          the CM threshold (operating point).

    NOTE:
    o     In relative terms, higher detection scores values are assumed to
          indicate stronger support for the bona fide hypothesis.
    o     You should provide real-valued soft scores, NOT hard decisions. The
          recommendation is that the scores are log-likelihood ratios (LLRs)
          from a bonafide-vs-spoof hypothesis based on some statistical model.
          This, however, is NOT required. The scores can have arbitrary range
          and scaling.
    o     Pfa_asv, Pmiss_asv, Pmiss_spoof_asv are in fractions, not percentages.

    References:

      [1] T. Kinnunen, K.-A. Lee, H. Delgado, N. Evans, M. Todisco,
          M. Sahidullah, J. Yamagishi, D.A. Reynolds: "t-DCF: a Detection
          Cost Function for the Tandem Assessment of Spoofing Countermeasures
          and Automatic Speaker Verification", Proc. Odyssey 2018: the
          Speaker and Language Recognition Workshop, pp. 312--319, Les Sables d'Olonne,
          France, June 2018 (https://www.isca-speech.org/archive/Odyssey_2018/pdfs/68.pdf)

      [2] ASVspoof 2019 challenge evaluation plan
          TODO: <add link>
    """

    # Sanity check of cost parameters
    if cost_model['Cfa_asv'] < 0 or cost_model['Cmiss_asv'] < 0 or \
            cost_model['Cfa_cm'] < 0 or cost_model['Cmiss_cm'] < 0:
        print('WARNING: Usually the cost values should be positive!')

    if cost_model['Ptar'] < 0 or cost_model['Pnon'] < 0 or cost_model['Pspoof'] < 0 or \
            np.abs(cost_model['Ptar'] + cost_model['Pnon'] + cost_model['Pspoof'] - 1) > 1e-10:
        sys.exit(
            'ERROR: Your prior probabilities should be positive and sum up to one.'
        )

    # Unless we evaluate worst-case model, we need to have some spoof tests against asv
    if Pmiss_spoof_asv is None:
        sys.exit(
            'ERROR: you should provide miss rate of spoof tests against your ASV system.'
        )

    # Sanity check of scores
    combined_scores = np.concatenate((bonafide_score_cm, spoof_score_cm))
    if np.isnan(combined_scores).any() or np.isinf(combined_scores).any():
        sys.exit('ERROR: Your scores contain nan or inf.')

    # Sanity check that inputs are scores and not decisions
    n_uniq = np.unique(combined_scores).size
    if n_uniq < 3:
        sys.exit(
            'ERROR: You should provide soft CM scores - not binary decisions')

    # Obtain miss and false alarm rates of CM
    Pmiss_cm, Pfa_cm, CM_thresholds = compute_det_curve(
        bonafide_score_cm, spoof_score_cm)

    # Constants - see ASVspoof 2019 evaluation plan
    C1 = cost_model['Ptar'] * (cost_model['Cmiss_cm'] - cost_model['Cmiss_asv'] * Pmiss_asv) - \
        cost_model['Pnon'] * cost_model['Cfa_asv'] * Pfa_asv
    C2 = cost_model['Cfa_cm'] * cost_model['Pspoof'] * (1 - Pmiss_spoof_asv)

    # Sanity check of the weights
    if C1 < 0 or C2 < 0:
        sys.exit(
            'You should never see this error but I cannot evalute tDCF with negative weights - please check whether your ASV error rates are correctly computed?'
        )

    # Obtain t-DCF curve for all thresholds
    tDCF = C1 * Pmiss_cm + C2 * Pfa_cm

    # Normalized t-DCF
    tDCF_norm = tDCF / np.minimum(C1, C2)

    # Everything should be fine if reaching here.
    if print_cost:

        print('t-DCF evaluation from [Nbona={}, Nspoof={}] trials\n'.format(
            bonafide_score_cm.size, spoof_score_cm.size))
        print('t-DCF MODEL')
        print('   Ptar         = {:8.5f} (Prior probability of target user)'.
              format(cost_model['Ptar']))
        print(
            '   Pnon         = {:8.5f} (Prior probability of nontarget user)'.
            format(cost_model['Pnon']))
        print(
            '   Pspoof       = {:8.5f} (Prior probability of spoofing attack)'.
            format(cost_model['Pspoof']))
        print(
            '   Cfa_asv      = {:8.5f} (Cost of ASV falsely accepting a nontarget)'
            .format(cost_model['Cfa_asv']))
        print(
            '   Cmiss_asv    = {:8.5f} (Cost of ASV falsely rejecting target speaker)'
            .format(cost_model['Cmiss_asv']))
        print(
            '   Cfa_cm       = {:8.5f} (Cost of CM falsely passing a spoof to ASV system)'
            .format(cost_model['Cfa_cm']))
        print(
            '   Cmiss_cm     = {:8.5f} (Cost of CM falsely blocking target utterance which never reaches ASV)'
            .format(cost_model['Cmiss_cm']))
        print(
            '\n   Implied normalized t-DCF function (depends on t-DCF parameters and ASV errors), s=CM threshold)'
        )

        if C2 == np.minimum(C1, C2):
            print(
                '   tDCF_norm(s) = {:8.5f} x Pmiss_cm(s) + Pfa_cm(s)\n'.format(
                    C1 / C2))
        else:
            print(
                '   tDCF_norm(s) = Pmiss_cm(s) + {:8.5f} x Pfa_cm(s)\n'.format(
                    C2 / C1))

    return tDCF_norm, CM_thresholds
