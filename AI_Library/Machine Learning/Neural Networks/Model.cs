using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks
{
	public abstract class Model : ILayer
	{
		public List<ILayer> forward_layers;
		public List<ILayer> param_layers;
		public Model()
		{
			forward_layers = new List<ILayer>();
			param_layers = new List<ILayer>();
		}
		public virtual List<Value> Forward(List<Value> x)
		{
			foreach (ILayer layer in forward_layers) x = layer.Forward(x);
			return x;
		}
		public List<Value> Parameters()
		{
			List<Value> output = new List<Value>();
			foreach (ILayer layer in param_layers) output.AddRange(layer.Parameters());
			return output;
		}
		public void NoGrad()
		{
			foreach (Value item in Parameters()) item.requires_grad = false;
			foreach (Dropout dropout in forward_layers.OfType<Dropout>()) dropout.is_train = false;
		}
		public void Eval()
		{
			NoGrad();
		}
		public void Train()
		{
			foreach (Value item in Parameters()) item.requires_grad = true;
            foreach (Dropout dropout in forward_layers.OfType<Dropout>()) dropout.is_train = true;
        }
		public void Save(string file_path)
		{
			List<Value> parameters = Parameters();
			using (StreamWriter sw = new StreamWriter(file_path))
			{
				for (int i = 0; i < parameters.Count; i++) sw.Write($"{parameters[i].data}{(i == parameters.Count-1 ? "" : " ")}");
			}
		}
		public void Load(string file_path)
		{
			List<Value> parameters = Parameters();
			string[] paramData = File.ReadAllText(file_path).Split(" ");
			Debug.Assert(paramData.Length == parameters.Count, $"ERROR: Loaded param size ({paramData.Length}) and model param size ({parameters.Count}) don't match");
			for(int i = 0; i < parameters.Count; i++)
			{
				double param = double.Parse(paramData[i]);
				parameters[i].data = param;
			}
        }
    }
}
