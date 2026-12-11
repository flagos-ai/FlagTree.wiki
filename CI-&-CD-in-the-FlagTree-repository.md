FlagTree’s CI/CD development has accelerated exponentially over the past year.
It not only serves as a quality gate but also enables rapid validation across multiple hardware backends, significantly improving R&D efficiency.

<img width="377" height="197" alt="image" src="https://github.com/user-attachments/assets/65c1889f-0921-47f0-84f5-f653fd66838e" />
<br>
<img width="366" height="235" alt="image" src="https://github.com/user-attachments/assets/f9309a3a-2b0a-4c39-ba16-341763c1c434" />
<br>
<img width="756" height="94" alt="image" src="https://github.com/user-attachments/assets/1a608201-8188-4170-ae5e-5688532720f0" />

|Backend|Unit test<br>& tutorials|FlagGems<br>test|FlagGems-vllm<br>test|Distributed<br>test|VLLM<br>test|CD|
|-------|------------------------|----------------|---------------------|-------------------|------------|--|
|nvidia3.6|✅|✅|✅|✅|✅|✅|
|amd3.6|✅|✅|✅|✅||✅|
|enflame3.6|✅|✅|✅||✅|✅|
|ascend3.5<br>910b(py312)|✅|✅|✅|✅||✅|
|ascend3.5<br>910b(py311)|✅|||✅|||
|ascend3.5<br>910c(py312)|✅|✅|✅|✅|||
|ascend3.5<br>910c(py311)|✅|✅|✅|✅|✅|✅|
|hcu3.6<br>bw1000|✅|✅|✅||✅|✅|
|hcu3.6<br>bw1101|✅|✅|✅|✅|✅||
|iluvatar3.6<br>BI-V150|✅|✅|✅|✅|✅|✅|
|metax3.6<br>C550|✅|✅|✅||✅|✅|
|mthreads3.6<br>S5000|✅|✅|✅||✅|✅|
|ppu3.6<br>810E|✅|✅|✅||✅|✅|
|tsingmicro3.7<br>TX81|✅|✅||||✅|
|xpu3.6<br>P800|✅|✅|✅||✅|✅|
|aipu3.3|✅|||||✅|
|evas3.6|✅||||||
|rpu3.6|✅||||||
|spacemit3.6|✅||||||
|sunrise3.6|✅||||||
|tileir3.6|✅|||||✅|


