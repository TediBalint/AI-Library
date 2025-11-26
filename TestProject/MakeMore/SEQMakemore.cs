using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Optim;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TestProject.MakeMore
{
	public class SEQMakemore : MakeMoreBase
	{
		private const int MAX_LENGTH = 16;
		private const double NOISE_VAL = 1 / 26;
		private const double CORRECT_VAL = 0.95;
		private Model model;
		public SEQMakemore(string _path, bool _is_onehot = true) : base(_path, _is_onehot)
		{
			setupModel();
		}
		public SEQMakemore(string _path, Model _model, bool _is_onehot = true) : base(_path, _is_onehot)
		{
			model = _model;
		}
		public void train(int epochs = 1, int max_words = 5000, bool safe = true, int print_every = 100)
		{
			model.Train();
			int word_count = 0;
			Adam optimizer = new Adam(model.Parameters(), 0.01);
			for (int epoch = 0; epoch < epochs; epoch++)
			{
				if (print_every > 0) Console.WriteLine($"Starting Epoch {epoch + 1}");
				int char_count = 0;
				double loss_sum = 0.0;
				for (int word_idx = 0; word_idx < words.Count; word_idx++)
				{
					word_count++;
					string word = words[word_idx] + ".";
					Value loss = 0.0;
					char input = '.';
					for (int i = 0; i < word.Length; i++)
					{
						char_count++;
						char correct_char = word[i];
						int correct_idx = stoi[correct_char];
						List<Value> target = Enumerable.Repeat(new Value(NOISE_VAL), 27).ToList();
						target[correct_idx] = new Value(CORRECT_VAL);
						int in_idx = stoi[input];
						List<Value> model_probes = Functional.SoftMax(model.Forward(P[in_idx]));
						loss += Functional.CrossEntropyLoss(model_probes, target);
						char out_char = itos[multinomial([.. model_probes.Select(x => x.data)])];
						if (safe) input = correct_char;
						else input = out_char;
					}
					loss_sum += loss.data;
					optimizer.zero_grad();
					loss.Backward();
					optimizer.step();
					if ((word_idx + 1) % print_every == 0 && print_every > 0) Console.WriteLine($"\tWord {word_idx + 1} | Loss: {loss_sum / char_count}");
					if (word_count > max_words)
					{
						if (print_every > 0) Console.WriteLine($"Exiting training because reached max words {max_words}\nepoch: {epoch + 1}\nLoss: {loss_sum / char_count}");
						return;
					}
				}
				if (print_every > 0) Console.WriteLine($"Epoch {epoch + 1} | Loss: {loss_sum / char_count}\n");
			}
		}
		public override string inference()
		{
			string output = "";
			int idx = 0;
			do
			{
				char inp_char = itos[idx];
				char output_char = inferChar(inp_char);
				if (output_char != '.') output += output_char;
				idx = stoi[output_char];
			}
			while (idx != 0 && output.Length < MAX_LENGTH);
			return output;
		}
		private char inferChar(char last)
		{
			int in_idx = stoi[last];
			List<Value> probs = P[in_idx];
			List<Value> model_probes = model.Forward(probs);
			model_probes = Functional.SoftMax(model_probes);
			int out_idx = multinomial([.. model_probes.Select(x => x.data)]);
			return itos[out_idx];
		}
		private void setupModel()
		{
			if (model == null)
			{
				RandomGen.SetSeed(42);
				model = new MLP(27, [27, 27], [Functional.ReLU, Functional.Identity]);
			}
		}
	}
}
