using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Utils;
using System.Net;

namespace TestProject.MakeMore
{
	public abstract class MakeMoreBase
	{
        protected string path;
		protected List<List<double>> char_counts;
		protected List<List<Value>> P;
		protected Dictionary<char, int> stoi;
		protected Dictionary<int, char> itos;
		protected static List<string> words;
		protected bool is_onehot = true;
        public MakeMoreBase(string _path, bool _is_onehot)
		{
			path = _path;
			start();
			is_onehot = _is_onehot;
		}
		protected List<Value> getModelInputList(char input)
		{
			if (is_onehot)
			{
				List<Value> output = [.. Enumerable.Repeat(0, stoi.Count)];
				output[stoi[input]] = 1;
				return output;
			}
			else return P[stoi[input]];
		}
		private void start() 
		{
			words = File.ReadAllLines(path).ToList();
			makeStoi();
			makeCharCounts();
			makeItos();
			makeP();
		}
		protected int multinomial(List<double> p)
		{
			double sum = p.Sum();
			double rand = RandomGen.GetDoubleInRange(0, sum);
			double cumulative = 0.0;
			for(int i = 0; i < p.Count; i++)
			{
				cumulative += p[i];
				if (rand <= cumulative) return i;
			}
			return p.Count - 1;
		}
		private void makeP()
		{
			P = new List<List<Value>>();
			for(int i = 0; i < char_counts.Count; i++)
			{
				P.Add(new List<Value>());
				double sum = char_counts[i].Sum();
				for(int j = 0; j < char_counts.Count; j++)
				{
					P[i].Add(new Value(char_counts[i][j] / sum, _requires_grad:false));
				}
			}
		}
		private void makeStoi()
		{
			stoi = new Dictionary<char, int>();
			List<char> chars = string.Join("", words).ToHashSet().ToList();
			chars.Sort();
			for (int i = 0; i < chars.Count; i++) stoi[chars[i]] = i + 1;
			stoi['.'] = 0;
		}
		private void makeItos()
		{
			itos = new Dictionary<int, char>();
			foreach (KeyValuePair<char, int> item in stoi) itos[item.Value] = item.Key;
		}
		private void makeCharCounts()
		{
			char_counts = new List<List<double>>();
			for (int i = 0; i < 27; i++)
			{ 
				char_counts.Add(new List<double>());
				for (int j = 0; j < 27; j++) char_counts[i].Add(0);
			}
			foreach (string word in words)
			{
				string chs = "." + word + ".";
				for (int i = 0; i < word.Length - 1; i++)
				{
					int ix1 = stoi[chs[i]];
					int ix2 = stoi[chs[i + 1]];
					char_counts[ix1][ix2]++;
				}
			}
		}
		public abstract string inference();
	}
}
