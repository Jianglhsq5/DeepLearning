import re

# # 基于空格与标点符号的分词
# sentence = "I learn natural language processing with dongshouxueNLP, too."
# # tokens = sentence.split(' ')
# # print(f'输入语句: {sentence}')
# # print(f"分词结果: {tokens}")
# # 去除句子中的,和.
# sentence = re.sub(pattern=r'\,|\.', repl='', string=sentence)
# tokens = sentence.split(' ')
# print(f"分词结果: {tokens}")

# 基于正则表达式的分词
sentence = "Did you spend $3.4 on arxiv.org for your pre-print?" + " No, it's free! It's ..."
# \w表示匹配a-z、A-Z、0-9和_这4种类型的字符
# +表示匹配前面的表达式1次或者多次
# \S表示出空格以外的所有字符
# \s表示空格字符串
# *表示匹配前面的表达式0次或者多次
# pattern = r"\w+"
# print(re.findall(pattern=pattern, string=sentence))
pattern = r"\w+|\S\w*"
print(re.findall(pattern=pattern, string=sentence))