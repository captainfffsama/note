---
title: "Blog: JEPA Explained: Why Robot AI Predicts Features, Not Pixels"
source: "https://wendy.dev/blog/jepa-architecture-explained"
author:
  - "[[Wendy Labs]]"
published: 2026-08-09
created: 2026-12-23
description: "JEPA is the architecture behind Meta's V-JEPA models, VL-JEPA, and a growing slice of robot learning. This guide explains it for developers coming from mobile and frontend, with interactive scenes showing why predicting features beats predicting pixels, how the architecture works, and how robots use it to plan."
tags:
  - "clippings"
---
## JEPA Explained: Why Robot AI Predicts Features, Not PixelsJEPA 解析：为什么机器人 AI 预测的是特征，而非像素

Wendy Labs · Wendy Labs Team · August 09, 2026  
Wendy Labs · Wendy Labs 团队 · 2026年8月9日

![](https://wendy.dev/images/blog/jepa-beach-input.webp)

Hide part of the world, then predict its meaning. That single change is the idea behind JEPA.  
隐藏世界的一部分，然后预测其含义。这一个改变，正是 JEPA 背后的核心思想。

A robot does not need to predict every pixel to imagine what happens next. JEPA predicts compact features instead, learning useful world models from far less data than robotics can usually provide. See the idea work in three interactive scenes and see why this change in prediction target is now driving real robot arms in the lab.  
机器人无需预测每一个像素，就能想象接下来会发生什么。相反，JEPA 预测的是紧凑的特征，从而能够利用远少于机器人领域通常所能提供的数据量，学习到有用的世界模型。通过三个交互式场景来了解这一理念是如何运作的，并探究为何预测目标的这一转变如今正在实验室中驱动着真实的机械臂。

## Why JEPA is interesting 为什么 JEPA 值得关注

You've probably seen tons of headlines about how data hungry the transformer LLM architecture is in order to learn. More data, more compute, and the model gets smarter. However, one massive problem with robotics is that there is no where near the amount of collectable data to train models like LLMs. LLM coding agents can just be fired up a ton of sandboxed reinforcement learning data; essentially getting the LLM to code for millions of hours. After all code is just bytes. But robots don't have this luxury. So we search for architectures that can learn from less data, and JEPA is one of the most promising.  
你可能已经见过大量关于Transformer大语言模型（LLM）架构在学习过程中多么依赖海量数据的头条新闻。更多的数据、更多的算力，模型就会变得更聪明。然而，机器人领域面临的一个巨大问题是，可收集的数据量远不足以训练像LLM这样的模型。LLM编程智能体可以直接利用大量沙盒强化学习数据进行训练，本质上就是让LLM编写数百万小时的代码。毕竟，代码只是字节而已。但机器人并没有这样的条件。因此，我们一直在寻找能够从更少数据中学习的架构，而JEPA正是其中最具潜力的架构之一。

If you build mobile or web apps, LLM APIs probably shaped your mental model of AI: send text in, stream text out. That model serves you well right up until you get curious about robots, and then it stops helping. The models moving robot arms today make different bets, and the loudest of those bets is JEPA. We came to robotics from app development ourselves at Wendy, and this post is the guide we wish we had.  
如果你开发移动或网页应用，LLM API 很可能塑造了你对 AI 的心智模型：输入文本，流式输出文本。这种模型一直很好用，直到你开始对机器人产生好奇，它就不再适用了。如今驱动机械臂的模型押注了不同的方向，其中呼声最高的便是 JEPA。我们 Wendy 团队自己也是从应用开发转型到机器人领域的，而这篇文章正是我们当初希望能看到的指南。

The short version of the story: Yann LeCun, one of the three researchers who shared the Turing Award for deep learning, published a [position paper in 2022](https://openreview.net/pdf?id=BZ5a1r-kVsf) arguing that the path to machines with common sense runs through architectures that predict features, meaning compact numeric summaries of a scene, rather than generating raw data. Meta then shipped a series of models built on that idea, ending with a video model that can drive a real robot arm in a lab it has never seen. In late 2025 LeCun left Meta to chase the idea full time, and by March 2026 his new company, AMI Labs, had reportedly [raised just over a billion dollars](https://fortune.com/2026/03/11/meta-ex-ai-boss-convinced-former-employer-betting-wrong-technology-raised-1-billion/) before releasing a single product. You do not have to agree with the bet to want to understand it.  
简而言之：因深度学习而共同获得图灵奖的三位研究人员之一 Yann LeCun，于 2022 年发表了一篇立场论文，认为通往具备常识的机器之路，在于构建能够预测特征（即场景的紧凑数值摘要）而非生成原始数据的架构。随后，Meta 推出了一系列基于该理念的模型，最终打造出一个能够在从未见过的实验室中驱动真实机械臂的视频模型。2025 年底，LeCun 离开 Meta 全职投身于这一理念；据报道，到 2026 年 3 月，他的新公司 AMI Labs 在尚未发布任何产品之前，就已筹集了略超 10 亿美元的资金。你不必认同这一赌注，但你或许想了解它。

## What JEPA is not JEPA 不是什么

A little honesty before we go any further. JEPA models are not chatbots and will not answer questions unless you bolt a language model onto it. The robot results near the end of this post, though genuinely impressive for how little robot data they needed, are far from solved manipulation: grasp success drops to 25 percent on box-shaped objects, you currently have to hand it goals as images, and planning horizons are short. And the generative camp isn't much worse for simple tasks so we can't just dismiss it in favor of JEPA. NVIDIA's Cosmos models power a competing strategy that generates synthetic robot training data offline, where rendering cost matters far less, and both approaches are getting results. The field has not picked a winner, which is precisely why it's a good time to understand both.  
在进一步深入之前，先说点实话。JEPA模型不是聊天机器人，除非你在它上面挂载一个语言模型，否则它不会回答问题。本文末尾展示的机器人实验结果，尽管就其所需的极少机器人数据量而言确实令人印象深刻，但距离彻底解决操控问题还差得很远：对于盒状物体，抓取成功率会下降到25%；目前你必须以图像的形式向它提供目标；而且其规划视野也很短。此外，生成式阵营在简单任务上的表现也并不差多少，因此我们不能仅仅为了支持JEPA而将其一概否定。英伟达的Cosmos模型支撑着一种竞争性策略，即离线生成合成机器人训练数据——在这种场景下渲染成本远没有那么重要——而且这两种方法都在取得成效。该领域尚未决出胜者，而这正是深入了解这两种方法的好时机。

So let's understand it. The whole thing starts with a question that sounds almost silly: when a model fills in a missing piece of the world, where should you grade its answer?  
那么，让我们来理解它吧。这一切都始于一个听起来几乎有些愚蠢的问题：当模型填补世界缺失的一角时，你应该在哪个层面上评判它的答案？

## Autocomplete worked for text, so why not for video?自动补全在文本上奏效了，那为什么不能用于视频呢？

LLMs learn by playing autocomplete by taking a mountain of text, hiding the next word, and training the model to guess it. Each token the LLM guesses is just a short chunk of text, roughly a word. This works beautifully for language partly because the menu of possible next tokens is small and fixed. There are tens of thousands of tokens, and spreading a bet across a few plausible ones is a perfectly good answer.  
大语言模型（LLM）通过玩“自动补全”游戏来学习：获取海量文本，隐藏下一个词，然后训练模型去猜测它。大语言模型猜测的每个词元（token）只是一小段文本，大致相当于一个词。这种方法在语言上效果极佳，部分原因在于可能的下一个词元的备选范围既小又固定。词元只有数万个，将预测概率分散到几个合理的选项上就是一个非常好的答案。

Now let's try the same trick on a robot's camera feed. Hide the next frame and ask the model to paint it, every pixel. Suddenly the menu of possible answers is astronomically large, and most of the differences between them are noise nobody could ever predict: which way each leaf on a tree flutters, exactly where the sunlight sparkles on water, the precise grain of a carpet. As LeCun puts it, "the real world is not entirely predictable." Punish a model for every wrong pixel and you force it to spend most of its capacity on exactly the details that matter least.  
现在，让我们在机器人的摄像头画面上尝试同样的技巧。隐藏下一帧，要求模型逐像素地将其绘制出来。突然之间，可能答案的集合变得极其庞大，而它们之间的大多数差异都是任何人都无法预测的噪声：树上每片叶子向哪个方向飘动、阳光在水面上闪烁的确切位置、地毯纹理的精确细节。正如 LeCun 所言，“现实世界并非完全可预测的。”如果因为每一个错误的像素而惩罚模型，就会迫使它把大部分容量花费在最不重要的细节上。

When many sharp answers are equally plausible, their safest pixel-level average is a blur. Grading the prediction in feature space avoids penalizing differences that do not change its meaning.  
当许多清晰的答案同样合理时，它们在像素级上最安全的平均值就是一片模糊。在特征空间中对预测结果进行评分，可以避免惩罚那些不改变其语义的差异。

One masked patch, many correct answers: where should the model be graded?  
一个被掩码遮蔽的图像块，多个正确答案：应该在哪里对模型进行评分？

The input the model sees  
模型看到的输入

<svg viewBox="0 0 320 240" role="img" aria-label="An impressionist painting of a beach with people, split into a grid of patches. One patch in the middle of the shoreline crowd is hidden and marked with a question mark."><line x1="80" y1="0" x2="80" y2="240" stroke="Canvas" stroke-width="1" opacity="0.7"></line><line x1="160" y1="0" x2="160" y2="240" stroke="Canvas" stroke-width="1" opacity="0.7"></line><line x1="240" y1="0" x2="240" y2="240" stroke="Canvas" stroke-width="1" opacity="0.7"></line><line x1="0" y1="80" x2="320" y2="80" stroke="Canvas" stroke-width="1" opacity="0.7"></line><line x1="0" y1="160" x2="320" y2="160" stroke="Canvas" stroke-width="1" opacity="0.7"></line><rect x="160" y="80" width="80" height="80" fill="Canvas"></rect><rect x="161" y="81" width="78" height="78" fill="none" stroke="#888" stroke-width="1.5" stroke-dasharray="5 4"></rect><text x="200" y="127" text-anchor="middle" font-size="26" fill="#888">?</text></svg>

The painting is chopped into patches and one patch is hidden. The model must fill it in from context. It clearly belongs to the crowd on the shoreline, but the exact figures could be painted many different ways.  
这幅画被切分成多个图块，其中一块被隐藏起来。模型必须根据上下文将其补全。它显然属于岸边的人群，但具体的人物形象可以有许多不同的画法。

Equally correct realities  
同样正确的现实

What a feature-graded model converges to  
特征分级模型收敛到的结果

people 人

sand 沙子

parasol 遮阳伞

sea 海

sky 天空

feature error: 特征误差： 2%

All four realities share one meaning: people strolling on sand. Predicting that summary is stable, and nothing gets blurred.  
这四种现实共享同一个含义：人们在沙滩上漫步。预测这一概括性语义是稳定的，且不会产生任何模糊。

This is the core JEPA argument. Grading predictions pixel by pixel forces the model to waste capacity on unpredictable detail. Grading them on a feature summary lets it focus on what is actually knowable. And yes, one of the four candidates above really is the painting's hidden patch, but nothing in the visible context can tell you which.  
这就是 JEPA 的核心论点。逐像素地评估预测结果会迫使模型将容量浪费在不可预测的细节上。而基于特征摘要进行评估，则能让模型专注于真正可知的内容。而且，是的，上述四个候选项中确实有一个是这幅画被隐藏的图块，但仅凭可见的上下文，你无法判断究竟是哪一个。

If you have ever maintained screenshot tests, you have already lived this problem. Pixel-perfect screenshot diffs are notoriously flaky, because antialiasing, timestamps, and cursor blinks change pixels without changing meaning. So teams reach for a steadier comparison: diff the DOM tree, or the view model, or an accessibility snapshot. It's the same interface, but the comparison happens at the level of what it means rather than how it renders. JEPA makes exactly that move, but for learning itself: stop grading the model on pixels, and grade it on a compact summary of meaning instead.  
如果你曾经维护过截图测试，你肯定已经遇到过这个问题。像素级精确的截图对比以极不稳定而著称，因为抗锯齿、时间戳和光标闪烁都会在不改变语义的情况下改变像素。因此，团队会转向更稳定的对比方式：对比 DOM 树、视图模型或无障碍快照。界面还是同一个界面，但对比发生在语义层面，而非渲染层面。JEPA 正是采取了这一举措，只不过是针对学习本身：不再以像素来评判模型，而是以紧凑的语义摘要来评判它。

Before we look at the architecture, we should pin down the vocabulary, because the papers lean on a few words constantly.  
在探讨架构之前，我们应该先明确相关术语，因为这些论文中频繁使用几个核心词汇。

## Jargon break: four words the papers will not stop using术语解析：论文中反复出现的四个词

- **Encoder.** A function that takes raw input (an image, a video clip, a sentence) and returns a fixed-size array of numbers. If it helps, think of the signature as `encode(image) -> number[1024]`. In modern AI the function happens to be a large neural network, but the contract really is that simple.  
	编码器（Encoder）。一个接收原始输入（图像、视频片段、句子）并返回固定大小数字数组的函数。如果有助于理解，可以将其签名视为 encode(image) -> number\[1024\]。在现代人工智能中，这个函数恰好是一个大型神经网络，但它的接口契约实际上就是这么简单。
- **Embedding.** The array that comes out of the encoder. The papers also call it a representation, sometimes a latent, and informally the features of the input. All of these names mean the same thing: a list of floats that summarizes the input. Useful embeddings have a lovely property, which is that similar inputs land near each other, so the distance between two embeddings measures how similar two inputs are in meaning.  
	嵌入（Embedding）。从编码器输出的数组。论文中也将其称为表征（representation），有时称为潜变量（latent），非正式地称为输入的特征（features）。所有这些名称都指代同一件事：一个概括输入的浮点数列表。有用的嵌入具有一个很好的特性，即相似的输入会落在彼此附近，因此两个嵌入之间的距离衡量了两个输入在语义上的相似程度。
- **Embedding space.** The set of all possible embeddings, treated like a map. Also called representation space, latent space, or feature space. When someone says a model "predicts in latent space," they mean its outputs are these arrays, not pixels or words.  
	嵌入空间。所有可能嵌入的集合，被视为一张地图。也被称为表征空间、潜在空间或特征空间。当人们说一个模型“在潜在空间中进行预测”时，指的是它的输出是这些数组，而非像素或词语。
- **Self-supervised learning.** Training without human labels. Nobody tags millions of images by hand. Instead, the data grades itself: hide part of it, predict the hidden part from the rest, score the guess, repeat. LLM autocomplete is self-supervised learning on text, so you already knew this one by a different name.  
	自监督学习。无需人工标注的训练。没有人会手动标注数百万张图像。相反，数据会自行评分：隐藏其中一部分，根据其余部分预测被隐藏的部分，对猜测结果进行评分，如此循环。大语言模型（LLM）的自动补全就是文本上的自监督学习，所以你其实早已以另一个名字了解过它了。

## What a JEPA actually isJEPA 究竟是什么

A JEPA is three networks wired together, and the whole trick *lives in where we measure the error*. There is a **context encoder** that sees the visible part of the input, a **target encoder** that sees the hidden part, and a **predictor** that tries to guess the target encoder's output from the context encoder's output. Notice that the predictor produces embeddings, never pixels. The training error is simply the distance between the predicted embeddings and the target embeddings, two short arrays of numbers.  
JEPA由三个相互连接的网络组成，其全部奥秘在于误差的度量位置。它包含一个接收输入可见部分的上下文编码器、一个接收隐藏部分的目标编码器，以及一个尝试根据上下文编码器的输出去猜测目标编码器输出的预测器。请注意，预测器生成的是嵌入，而非像素。训练误差仅仅是预测嵌入与目标嵌入之间的距离，这两者都是简短的数字数组。

One training example passes through all three parts below.  
一个训练样本会经过以下三个部分。

The three parts of a JEPA: two encoders and a predictor  
JEPA 的三个组成部分：两个编码器和一个预测器

<svg viewBox="0 0 760 340" role="img" aria-label="Diagram of the JEPA architecture. An input image flows into a context encoder and a target encoder. A predictor turns context vectors into predicted vectors, which are compared with the target vectors. The comparison happens between vectors, not pixels."><defs><marker id="jepa-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z" fill="#888"></path></marker></defs><g><text x="28" y="118" font-size="11" fill="#888">Input patches</text> <rect x="28" y="130" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="54" y="130" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="80" y="130" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="106" y="130" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="28" y="156" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="54" y="156" width="24" height="24" fill="#d95926" opacity="0.85" stroke="#d95926"></rect><rect x="80" y="156" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="106" y="156" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="28" y="182" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="54" y="182" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><rect x="80" y="182" width="24" height="24" fill="#d95926" opacity="0.85" stroke="#d95926"></rect><rect x="106" y="182" width="24" height="24" fill="#3987e5" opacity="0.5" stroke="none"></rect><text x="28" y="224" font-size="10" fill="#3987e5">■ context (visible)</text> <text x="28" y="238" font-size="10" fill="#d95926">■ targets (hidden)</text></g> <path d="M138 138 C 220 60, 240 60, 288 60" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><g opacity="1" style="transition:opacity 0.4s"><rect x="290" y="34" width="150" height="52" fill="#888" stroke="#ccc" stroke-width="1"></rect><text x="365" y="56" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">target encoder</text> <text x="365" y="74" text-anchor="middle" font-size="10" fill="#888">sees the hidden patches</text></g> <path d="M440 60 L 528 60" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><g opacity="1" style="transform: none; transform-origin: 50% 50%; transform-box: fill-box;"><g transform="translate(532 42)"><rect width="26" height="36" fill="Canvas" stroke="#d95926" stroke-width="1.5"></rect><rect x="4" y="5" width="16.2" height="4" fill="#d95926"></rect><rect x="4" y="13" width="9" height="4" fill="#d95926"></rect><rect x="4" y="21" width="13.5" height="4" fill="#d95926"></rect><rect x="4" y="29" width="6.3" height="4" fill="#d95926"></rect></g><g transform="translate(566 42)"><rect width="26" height="36" fill="Canvas" stroke="#d95926" stroke-width="1.5"></rect><rect x="4" y="5" width="7.2" height="4" fill="#d95926"></rect><rect x="4" y="13" width="15.299999999999999" height="4" fill="#d95926"></rect><rect x="4" y="21" width="5.3999999999999995" height="4" fill="#d95926"></rect><rect x="4" y="29" width="12.6" height="4" fill="#d95926"></rect></g></g><text x="532" y="30" font-size="10" fill="#888" opacity="1" style="transition:opacity 0.4s">target vectors</text> <path d="M138 182 C 200 260, 210 260, 238 260" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><g opacity="1" style="transition:opacity 0.4s"><rect x="240" y="234" width="140" height="52" fill="#888" stroke="#ccc" stroke-width="1"></rect><text x="310" y="256" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">context encoder</text> <text x="310" y="274" text-anchor="middle" font-size="10" fill="#888">sees only the visible patches</text></g> <path d="M380 260 L 418 260" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><g opacity="1" style="transition:opacity 0.4s"><rect x="420" y="234" width="110" height="52" fill="#888" stroke="#ccc" stroke-width="1"></rect><text x="475" y="256" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">predictor</text> <text x="475" y="274" text-anchor="middle" font-size="10" fill="#888">guesses the rest</text></g> <path d="M530 260 L 558 260" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><g opacity="1" style="transform: none; transform-origin: 50% 50%; transform-box: fill-box;"><g transform="translate(562 242)"><rect width="26" height="36" fill="Canvas" stroke="#199e70" stroke-width="1.5"></rect><rect x="4" y="5" width="15.299999999999999" height="4" fill="#199e70"></rect><rect x="4" y="13" width="9.9" height="4" fill="#199e70"></rect><rect x="4" y="21" width="12.6" height="4" fill="#199e70"></rect><rect x="4" y="29" width="7.2" height="4" fill="#199e70"></rect></g><g transform="translate(596 242)"><rect width="26" height="36" fill="Canvas" stroke="#199e70" stroke-width="1.5"></rect><rect x="4" y="5" width="8.1" height="4" fill="#199e70"></rect><rect x="4" y="13" width="14.4" height="4" fill="#199e70"></rect><rect x="4" y="21" width="6.3" height="4" fill="#199e70"></rect><rect x="4" y="29" width="11.700000000000001" height="4" fill="#199e70"></rect></g></g><text x="562" y="296" font-size="10" fill="#888" opacity="1" style="transition:opacity 0.4s">predicted vectors</text> <g opacity="1" style="transition:opacity 0.4s"><text x="475" y="318" text-anchor="middle" font-size="10" fill="#888">+ location of each hidden patch</text> <path d="M475 306 L 475 290" fill="none" stroke="#888" stroke-width="1.5" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path></g><g opacity="0.12" style="transition:opacity 0.4s"><path d="M610 88 C 660 120, 660 200, 610 236" fill="none" stroke="#199e70" stroke-width="1.8" marker-end="url(#jepa-arrow)" marker-start="url(#jepa-arrow)"></path><rect x="636" y="140" width="104" height="44" fill="#888" stroke="#199e70" stroke-width="1.2"></rect><text x="688" y="158" text-anchor="middle" font-size="11" font-weight="600" fill="currentColor">error = distance</text> <text x="688" y="173" text-anchor="middle" font-size="9.5" fill="#888">between vectors</text></g> <g opacity="0.12" style="transition:opacity 0.4s"><path d="M300 232 C 270 170, 280 110, 302 90" fill="none" stroke="#888" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#jepa-arrow)" opacity="1" style="transition:opacity 0.4s"></path><text x="252" y="160" font-size="10" fill="#888">slow copy</text> <text x="252" y="173" font-size="10" fill="#888">(no learning here)</text></g></svg>

3\. Predict.The predictor takes the context vectors plus the location of each hidden patch, and guesses the target vectors. It outputs vectors, never pixels.  
3\. 预测。预测器接收上下文向量以及每个隐藏图像块的位置，并猜测目标向量。它输出的是向量，绝不输出像素。

That's the whole architecture, and the name suddenly makes sense: both the visible context and the hidden target get **embedded**, jointly, and one embedding is **predicted** from the other. Because the error lives in embedding space, the target encoder is free to discard unpredictable detail. If we can't predict the exact arrangement of leaves, the encoder learns to stop encoding it and wastes no capacity chasing it. A generative model never gets that option, because its training grades every pixel, including the hopeless ones.  
这就是整个架构，它的名字也一下子说得通了：可见的上下文和隐藏的目标被联合嵌入，其中一个嵌入由另一个嵌入预测得出。由于误差存在于嵌入空间中，目标编码器可以自由地丢弃不可预测的细节。如果我们无法预测树叶的确切排列，编码器就会学会停止对其编码，从而不会浪费容量去追逐它。生成模型永远不会有这种选择，因为它的训练会对每一个像素进行评分，包括那些毫无希望的像素。

## The cheating problem, and the slow copy that fixes it“作弊”问题，以及解决该问题的慢速副本

At this point the sharp-eyed reader might notice that this setup has an exploit. *If both encoders learn freely, the laziest way to win is for every encoder to output the same constant array for every input.* The prediction is then trivially perfect, the error is zero, and the model has learned nothing at all. The papers call this **representation collapse**, and it's the reason joint-embedding methods took years to tame.  
此时，敏锐的读者可能会注意到这种设置存在一个漏洞。如果两个编码器自由学习，最偷懒的“获胜”方式就是让每个编码器对所有输入都输出相同的常量数组。这样一来，预测就轻而易举地达到了完美，误差为零，但模型却什么也没有学到。论文中将这种现象称为表征坍缩（representation collapse），这也是联合嵌入方法耗费数年才得以驯服的原因。

The fix I-JEPA and V-JEPA use is delightfully simple: nobody ever trains the target encoder directly. Instead, its weights (the numbers inside the network that training adjusts) are an **exponential moving average** of the context encoder's weights, which is just a smoothed, slowly trailing copy, the same rolling-average idea you would use to smooth a noisy sensor reading or debounce a jittery value in a UI. The context encoder learns, and the target encoder drifts along behind it on a delay. Because the target keeps moving on its own schedule, the constant-output cheat stops being a stable solution, which pushes the system toward embeddings with real content. As a bonus, this is cheap because there is no second training process, only a weighted copy of the weights.  
I-JEPA 和 V-JEPA 所采用的解决方法简单得令人欣喜：从来没有人直接训练目标编码器。相反，它的权重（即网络内部在训练过程中进行调整的数值）是上下文编码器权重的指数移动平均——这本质上只是一个经过平滑处理、缓慢滞后的副本，就像你用来平滑带噪传感器读数或对用户界面中抖动数值进行去抖动的滑动平均思路一样。上下文编码器负责学习，而目标编码器则带有延迟地紧随其后缓慢漂移。由于目标编码器按照自己的节奏不断移动，输出恒定值的“作弊”方式便不再是一个稳定的解，从而促使系统生成包含真实内容的嵌入表示。此外，这种做法的成本很低，因为不需要第二个训练过程，只需对权重进行加权复制即可。

Every gradient step changes the context encoder immediately, while the target encoder follows through a smoothed moving average. Momentum controls how far it trails.  
每一次梯度更新都会立即改变上下文编码器，而目标编码器则通过平滑移动平均来随之更新。动量控制着它滞后的程度。

The slow copy: the target encoder trails the context encoder  
慢速副本：目标编码器滞后于上下文编码器

Gradient step 0 of 8: the context jumps, the target glides. 梯度步 0/8：上下文跳跃，目标平滑移动。

<svg viewBox="0 0 640 330" role="img" aria-label="Two encoder boxes side by side, each showing five weight bars. Gradient steps make the context encoder bars jump abruptly while the target encoder bars glide smoothly after them. Below, a chart traces one weight over time: a jagged blue step line for the context encoder and a smooth orange curve trailing it for the target encoder."><text x="155" y="26" text-anchor="middle" font-size="12" font-weight="600" fill="#3987e5">context encoder</text> <text x="155" y="42" text-anchor="middle" font-size="10" fill="#888">trained by gradient steps</text> <rect x="55" y="52" width="200" height="100" fill="none" stroke="#3987e5" stroke-width="1.5"></rect><g><rect x="71" y="102" width="24" height="44" fill="#3987e5"></rect><rect x="107" y="102" width="24" height="44" fill="#3987e5"></rect><rect x="143" y="102" width="24" height="44" fill="#3987e5"></rect><rect x="179" y="102" width="24" height="44" fill="#3987e5"></rect><rect x="215" y="102" width="24" height="44" fill="#3987e5"></rect></g><line x1="263" y1="102" x2="369" y2="102" stroke="#888" stroke-width="1.5"></line><polygon points="377,102 367,97 367,107" fill="#888"></polygon><text x="320" y="92" text-anchor="middle" font-size="11" fill="#888">EMA copy</text> <text x="320" y="118" text-anchor="middle" font-size="9.5" fill="#888">target = 0.99 × target</text> <text x="320" y="131" text-anchor="middle" font-size="9.5" fill="#888">+ 0.01 × context</text> <text x="485" y="26" text-anchor="middle" font-size="12" font-weight="600" fill="#d95926">target encoder</text> <text x="485" y="42" text-anchor="middle" font-size="10" fill="#888">never trained, only follows</text> <rect x="385" y="52" width="200" height="100" fill="none" stroke="#d95926" stroke-width="1.5"></rect><g><rect x="401" y="102" width="24" height="44" fill="#d95926"></rect><rect x="437" y="102" width="24" height="44" fill="#d95926"></rect><rect x="473" y="102" width="24" height="44" fill="#d95926"></rect><rect x="509" y="102" width="24" height="44" fill="#d95926"></rect><rect x="545" y="102" width="24" height="44" fill="#d95926"></rect></g><text x="40" y="200" font-size="10" fill="#888">the first weight of each encoder, over time</text><line x1="91.7391304347826" y1="210" x2="91.7391304347826" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="143.4782608695652" y1="210" x2="143.4782608695652" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="195.21739130434784" y1="210" x2="195.21739130434784" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="246.9565217391304" y1="210" x2="246.9565217391304" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="298.69565217391306" y1="210" x2="298.69565217391306" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="350.4347826086957" y1="210" x2="350.4347826086957" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="402.17391304347825" y1="210" x2="402.17391304347825" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="453.9130434782608" y1="210" x2="453.9130434782608" y2="300" stroke="#ccc" stroke-width="1" stroke-dasharray="2 4"></line><line x1="40" y1="300" x2="600" y2="300" stroke="#ccc" stroke-width="1.5"></line><polyline points="40,255 40,255" fill="none" stroke="#3987e5" stroke-width="2"></polyline></svg>

Every gradient step jolts the blue weights to a new value. The orange weights never train; each moment they move a small fraction of the way toward wherever the blue weights are right now, which is all an exponential moving average is. Flip the momentum to see the trail tighten or stretch: with high momentum the target barely flinches at any single step, and that steadiness is what makes it a goalpost worth predicting.  
每一步梯度更新都会使蓝色权重骤变到一个新值。橙色权重从不直接训练；在每一时刻，它们只是向蓝色权重当前所在的位置移动一小段距离，这正是指数移动平均的全部原理。切换动量以观察轨迹是如何收紧或拉长的：在高动量下，目标在任何单步中都几乎纹丝不动，而正是这种稳定性使其成为一个值得预测的目标基准。

Researchers found the trick a little unsatisfying, since it works better than anyone can fully explain. In November 2025, LeCun and Randall Balestriero published [LeJEPA](https://arxiv.org/abs/2511.08544), which replaces the moving-average machinery with a single extra penalty term in the training error, plus a proof of why that penalty prevents collapse. The details are beyond this post, but the direction is worth knowing: the architecture is getting simpler and better understood.  
研究人员觉得这个技巧有点令人不太满意，因为它的效果好得连任何人都无法完全解释。2025年11月，LeCun 和 Randall Balestriero 发布了 LeJEPA，它用训练误差中的一个额外惩罚项取代了移动平均机制，并附带了关于该惩罚项为何能防止坍缩的证明。具体细节超出了本文的讨论范围，但这一方向值得了解：该架构正变得越来越简单，也越来越容易被理解。

## The family tree: I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA家族谱系：I-JEPA、V-JEPA、V-JEPA 2、VL-JEPA

The idea shipped as a series of models, each pointing the same architecture at a bigger slice of the world.  
这一理念催生了一系列模型，每个模型都将相同的架构应用于更大范围的现实世界。

| Model 模型 | Released 发布时间 | Learns from 学习自 | Predicts 预测 |
| --- | --- | --- | --- |
| I-JEPA | June 2023 | photos | features of hidden image regions |
| V-JEPA | February 2024 | video | features of hidden clips in space and time |
| V-JEPA 2 | June 2025 | video, then robot data | features of what happens next |
| VL-JEPA | December 2025 | video and text | features of the answer's meaning |

**[I-JEPA](https://arxiv.org/abs/2301.08243)** proved the idea on still images. Hide a few regions of a photo, predict their features from the rest. The headline was efficiency: Meta trained a 632 million parameter vision model (parameters are the adjustable numbers inside a network, the same things we called weights a section ago) on ImageNet, the classic million-image research dataset, with 16 GPUs in under 72 hours. The paper reports that as roughly 2 to 10 times fewer GPU hours than comparable methods, while learning stronger features. This efficiency is extremely notable since the architecture didn't spend unnecessary GPU resources on unpredictable details.

**[V-JEPA](https://arxiv.org/abs/2404.08471)** moved to video, hiding large chunks of each clip across both space and time. Meta reported it reached the same quality as pixel-based training from 1.5 to 6 times less data and compute, and the features it learned, reused as-is with no further training (the papers call this frozen), turned out to be very good at questions like "what action is happening here," which is precisely the kind of understanding a robot needs before it can act.

**[V-JEPA 2](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)** scaled the recipe to a 1.2 billion parameter model trained on over a million hours of internet video. It set new marks on motion-understanding benchmarks, and, more importantly for us, it became the foundation for the robot work in the next section. Meta [released the code and weights](https://github.com/facebookresearch/vjepa2) for commercial and research use, and the encoder loads straight from Hugging Face.

**[VL-JEPA](https://arxiv.org/abs/2512.10942)** is the newest branch, and it points the same trick at language. A standard vision-language model answers a question about a video by generating text one token at a time. VL-JEPA instead predicts a single embedding of what the whole answer should mean, and only runs a small text decoder when someone actually needs to read it. In the paper's controlled comparison it beat token-by-token training while training half as many parameters, and in streaming settings it can skip nearly two thirds of decoding work by staying silent until the meaning of the scene actually changes. As of this writing it's a paper without released weights, but it completes the pattern: images, video, action, and now language, all learned by predicting meaning instead of raw output.

There is also active work running the connection in reverse: [LLM-JEPA](https://arxiv.org/abs/2509.14252) adds a JEPA-style feature-prediction objective on top of ordinary LLM training and reports consistent gains. The two worlds are converging from both directions.

## The robotics payoff: a model that can imagine outcomes

Everything above is perception: understanding what is in front of the camera. Robotics needs one more ingredient, a **world model**, which is any model that answers "if I take this action, what happens next?" Give a robot that, and planning stops being guesswork: it can audition actions in imagination and only perform the winner.

This is exactly what Meta built on top of V-JEPA 2, called **V-JEPA 2-AC** (action-conditioned). They froze the big video encoder and trained a much smaller predictor, about 300 million parameters, that takes the current scene's features plus a candidate arm movement and predicts the features of the resulting scene. The startling part is the training data: under 62 hours of robot recordings from DROID, a public dataset of arm demonstrations, with no rewards and no task labels. They dropped the result onto Franka robot arms in two labs it had never seen, with no practice runs in those rooms (the papers call this zero-shot), and it picked and placed novel objects with 65 to 80 percent success.

The planner selects a gripper target; inverse kinematics converts it into joint angles, following the division of labor described in the [inverse kinematics post](https://wendy.dev/blog/inverse-kinematics-robot-arms).

How a robot plans with a world model: imagine, score, act, repeat

Step 1 of 3Imagining three candidate gripper targets in feature space...

<svg viewBox="0 0 640 310" role="img" aria-label="A three-link robot arm repeatedly imagines candidate gripper positions as ghost grippers, scores each one by predicted distance to a cup, executes the best move with an inverse kinematics solver, and finally lowers its gripper down onto the cup."><line x1="40" y1="270" x2="600" y2="270" stroke="#ccc" stroke-width="2"></line><g transform="translate(380 270)"><path d="M-16 0 L -12 -28 L 12 -28 L 16 0 Z" fill="none" stroke="#d95926" stroke-width="2.5"></path><text x="0" y="20" text-anchor="middle" font-size="11" fill="#d95926">goal: cup</text></g><g opacity="1"><path d="M238 141 Q 269 94 300 140" fill="none" stroke="#888" stroke-width="1.2" stroke-dasharray="4 4"></path><g transform="translate(300 140)"><g opacity="0.45"><rect x="-5" y="-40" width="10" height="18" fill="#888"></rect><path d="M-13 -24 L -13 0 L -7 0 L -7 -14 L 7 -14 L 7 0 L 13 0 L 13 -24 Z" fill="#888"></path></g></g></g><g opacity="1"><path d="M238 141 Q 224 64 210 110" fill="none" stroke="#888" stroke-width="1.2" stroke-dasharray="4 4"></path><g transform="translate(210 110)"><g opacity="0.45"><rect x="-5" y="-40" width="10" height="18" fill="#888"></rect><path d="M-13 -24 L -13 0 L -7 0 L -7 -14 L 7 -14 L 7 0 L 13 0 L 13 -24 Z" fill="#888"></path></g></g></g><g opacity="1"><path d="M238 141 Q 209 95 180 200" fill="none" stroke="#888" stroke-width="1.2" stroke-dasharray="4 4"></path><g transform="translate(180 200)"><g opacity="0.45"><rect x="-5" y="-40" width="10" height="18" fill="#888"></rect><path d="M-13 -24 L -13 0 L -7 0 L -7 -14 L 7 -14 L 7 0 L 13 0 L 13 -24 Z" fill="#888"></path></g></g></g><rect x="116" y="250" width="68" height="20" fill="#888" stroke="#ccc"></rect><line x1="150" y1="250" x2="120.25937351215381" y2="102.97790936015627" stroke="#888" stroke-width="11" stroke-linecap="round"></line><line x1="120.25937351215381" y1="102.97790936015627" x2="238" y2="60.99999999999999" stroke="#888" stroke-width="8" stroke-linecap="round"></line><line x1="238" y1="60.99999999999999" x2="238" y2="103" stroke="#888" stroke-width="5" stroke-linecap="round"></line><circle cx="150" cy="250" r="6" fill="#3987e5"></circle><circle cx="120.25937351215381" cy="102.97790936015627" r="5" fill="#3987e5"></circle><circle cx="238" cy="60.99999999999999" r="4" fill="#3987e5"></circle><g transform="translate(238 141) rotate(0)"><g opacity="1"><rect x="-5" y="-40" width="10" height="18" fill="#3987e5"></rect><path d="M-13 -24 L -13 0 L -7 0 L -7 -14 L 7 -14 L 7 0 L 13 0 L 13 -24 Z" fill="#3987e5"></path></g></g></svg>

This loop is called model-predictive control. V-JEPA 2-AC runs exactly this pattern: encode the current camera frame and the goal image into features, imagine candidate movements forward in feature space, score each imagined future by its distance to the goal features, execute the best first move, and re-plan from what the camera actually sees next. The little arm here follows each executed target with a small inverse kinematics solver, built the same way as the solvers in our inverse kinematics post.

The loop has a name, model-predictive control, but the logic fits in a sentence: propose many candidate movements, imagine each one's outcome in feature space, score each imagined future by its distance to the goal image's features, execute the best first move, look at the camera, and re-plan. The loop never renders anything. The imagination is pure embedding math, which is why it's fast: V-JEPA 2-AC plans each action in about 16 seconds on a single consumer GPU, where a comparable generative world model (NVIDIA's Cosmos, in the paper's comparison) took around 4 minutes per action, because it has to paint video frames for every future it considers.

The same pattern keeps appearing elsewhere. [DINO-WM](https://arxiv.org/abs/2411.04983), from LeCun's and Lerrel Pinto's groups at NYU, froze an off-the-shelf image encoder and trained only a small predictor over its features, then planned exactly the same way, and it beat much heavier world models on pushing and maze tasks. And [VLA-JEPA](https://arxiv.org/abs/2602.10098), now shipped in Hugging Face's LeRobot library, uses a V-JEPA 2 world model purely as an extra training signal for a robot policy, which is the network that maps what the robot sees to what it does next: the world model never runs on the robot at all, yet the policy it shaped scores about 96.5 percent on the LIBERO manipulation benchmark. The JEPA recipe in the wild is a frozen big encoder, a small trainable predictor, and planning or learning in feature space.

## Why this matters for Local AI

Here is the part we care about most at Wendy. Look at what actually has to run on the robot in the planning loop above: an encoder pass over a camera frame, then a few hundred imagined futures, each one a forward run of a 300 million parameter predictor over arrays of numbers. There is no video generation and no cloud round trip. That workload is in the same weight class as models developers already run on Jetson-class boards today (we keep a running guide to [which LLMs fit on Orin Nano and Thor](https://wendy.dev/blog/recommended-llms-jetson-orin-nano-thor-wendyos), and a 300M predictor is modest by comparison). Fair warning on the numbers: the paper measured the 16 seconds per action figure on a desktop RTX 4090, so treat on-robot latency as an argument from model size rather than a published benchmark, for now.

The rest of the stack is the unglamorous part we build for. A JEPA planner outputs gripper poses, and the inverse kinematics layer still has to turn those poses into joint angles. The camera pipeline, the policy, the planner, and the safety logic all have to ship to a fleet of devices, update without bricking anything, and roll back when an experiment goes wrong. On [WendyOS](https://wendy.dev/blog/wendyos-preview-nvidia-jetson-orin-nano), each of those pieces is just a containerized app you deploy with `wendy run`, whether the model inside it is a YOLO detector or a V-JEPA 2 predictor.

## Where to start as a developer

Three practical on-ramps, in increasing order of commitment. First, load the [V-JEPA 2 encoder from Hugging Face](https://github.com/facebookresearch/vjepa2), feed it video frames, and use the embeddings for search or classification: the experience is close to calling an embeddings API, except it runs on your own machine. Second, install LeRobot and run its VLA-JEPA policy on the LIBERO benchmark to see the training-signal version in action. Third, put a Jetson on your desk, flash it, and make the deployment problem real, which is the part our [quickstart](https://wendy.dev/quickstart) exists for. However far you go, you now know what the papers mean when they say a robot is predicting the future: it measures the distance to the goal in feature space instead of painting pixels.

## Sources

- Yann LeCun. [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf?id=BZ5a1r-kVsf). Position paper, OpenReview, June 2022.
- M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, and N. Ballas. [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA). CVPR 2023.
- A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran, and N. Ballas. [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (V-JEPA). 2024.
- Meta AI. [Introducing V-JEPA 2](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/). Blog post and [paper](https://arxiv.org/abs/2506.09985), June 2025. Code and weights at [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2).
- D. Chen, M. Shukor, T. Moutakanni, et al. [VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language](https://arxiv.org/abs/2512.10942). December 2025.
- G. Zhou, H. Pan, Y. LeCun, and L. Pinto. [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983). ICML 2025.
- Sun et al. [VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model](https://arxiv.org/abs/2602.10098). February 2026. Shipped in Hugging Face LeRobot v0.6.0.
- H. Huang, Y. LeCun, and R. Balestriero. [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252). September 2025.
- R. Balestriero and Y. LeCun. [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544). November 2025.
- Fortune. [Coverage of AMI Labs' $1.03 billion seed round](https://fortune.com/2026/03/11/meta-ex-ai-boss-convinced-former-employer-betting-wrong-technology-raised-1-billion/). March 2026.

Get started

## Start with one device. Close the loop around it.

Use WendyOS on your hardware or add Wendy Agent to an existing Linux or Apple Silicon Mac. Connect sensors, run your code, and carry what you learn into the next release.