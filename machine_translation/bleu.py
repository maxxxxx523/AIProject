from collections import Counter
import math
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def calculate_bleu(candidate, references, max_n=4):
    """
    计算 BLEU 分数
    :param candidate: 机器翻译结果
    :param references: 参考翻译
    :param max_n: 最大的 n-gram 匹配级别
    :return: BLEU 分数
    """
    # 使用 NLTK 的 BLEU 工具计算
    smoothie = SmoothingFunction().method1
    score = sentence_bleu(references, candidate, smoothing_function=smoothie, weights=[1/max_n]*max_n)
    return score

# 示例
candidate = ["the", "cat", "is", "on", "the", "mat"]
references =[["the","cat","sits","on","the","mat"],["there","is","a","cat","on","the","mat"]]
print("BLEU Score:",calculate_bleu(candidate,references))