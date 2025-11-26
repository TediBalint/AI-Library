using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model
{
	public abstract class Model : ILayer
	{
		public Model()
		{
			layers = new List<ILayer>();
		}
		public List<ILayer> layers;
		public virtual List<Value> Forward(List<Value> x)
		{
			foreach (ILayer layer in layers) x = layer.Forward(x);
			return x;
		}
		public List<Value> Parameters()
		{
			List<Value> output = new List<Value>();
			foreach (ILayer layer in layers) output.AddRange(layer.Parameters());
			return output;
		}
		public void NoGrad()
		{
			foreach (Value item in Parameters()) item.requires_grad = false;
		}
		public void Eval()
		{
			NoGrad();
		}
		public void Train()
		{
			foreach (Value item in Parameters()) item.requires_grad = true;
		}
	}
}
